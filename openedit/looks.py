"""Starter looks (recipes) and the deterministic auto-grade used as the no-AI baseline.

Looks are authored approximations of well-known styles, not film emulations; names are neutral on purpose.
"""
import numpy as np

from .recipe import LUMA, grade, sanitize

LOOKS = {
    "Teal & Orange": dict(contrast=.3, saturation=.05, shadow_hue=200, shadow_amt=.55, high_hue=35, high_amt=.5,
                          orange_sat=.15, aqua_sat=.2, blue_hue=-.4, rolloff=.3, blacks=.15),
    "Golden Hour": dict(temp=.35, tint=.05, contrast=.2, shadows=.2, highlights=-.2, vibrance=.25, high_hue=40,
                        high_amt=.5, shadow_hue=15, shadow_amt=.2, rolloff=.4),
    "Moody Blue": dict(temp=-.25, contrast=.35, saturation=-.15, shadow_hue=220, shadow_amt=.6, blacks=.1,
                       exposure=-.2, highlights=-.2, vignette=.3),
    "Matte Film": dict(contrast=-.05, blacks=.8, saturation=-.12, shadow_hue=190, shadow_amt=.25, high_hue=50,
                       high_amt=.25, rolloff=.5, grain=.35),
    "Kodak Warm": dict(temp=.2, contrast=.2, saturation=.1, shadow_hue=170, shadow_amt=.2, high_hue=45,
                       high_amt=.3, green_hue=-.2, green_sat=-.15, blacks=.2, grain=.25, rolloff=.35),
    "Fuji Cool": dict(temp=-.12, tint=-.1, contrast=.2, green_sat=.1, shadow_hue=180, shadow_amt=.3, blacks=.12,
                      blue_sat=.1, grain=.2),
    "Noir": dict(saturation=-1, contrast=.55, blacks=-.1, shadows=-.2, highlights=-.15, vignette=.45, grain=.4),
    "Bleach Bypass": dict(saturation=-.45, contrast=.5, shadows=-.1, highlights=.1, blacks=-.05, grain=.25),
    "Dusty Pastel": dict(saturation=-.2, contrast=-.2, blacks=.6, shadows=.3, high_hue=330, high_amt=.2,
                         shadow_hue=200, shadow_amt=.2, exposure=.2),
    "Neon Night": dict(contrast=.4, saturation=.2, shadow_hue=260, shadow_amt=.5, high_hue=320, high_amt=.35,
                       magenta_sat=.2, blue_sat=.25, blacks=-.05, rolloff=.3),
    "Clean Pop": dict(contrast=.2, vibrance=.4, saturation=.05, shadows=.15, highlights=-.1, whites=.1),
    "Sunset Fade": dict(temp=.3, tint=.15, saturation=.1, blacks=.45, high_hue=20, high_amt=.5, shadow_hue=300,
                        shadow_amt=.3, contrast=.1, rolloff=.4),
}


def look(name):
    return sanitize(LOOKS[name])


def stats(x):
    """Cheap scene statistics on a preview-sized image (also fed to the AI as text)."""
    L = x @ LUMA
    p = np.percentile(L, [0.5, 5, 50, 95, 99.5])
    m = x.reshape(-1, 3).mean(0)
    return {"black": float(p[0]), "p5": float(p[1]), "median": float(p[2]), "p95": float(p[3]),
            "white": float(p[4]), "mean_rgb": [round(float(v), 3) for v in m],
            "clip_hi": float((x.max(-1) > .995).mean()), "clip_lo": float((x.max(-1) < .01).mean())}


def auto_grade(x):
    """Deterministic 'no AI' baseline: expose to a sensible median, set black/white, gentle warmth-neutral WB,
    mild S-curve and vibrance. Works on a preview-sized image, returns a recipe."""
    s = stats(x)
    r = {}
    med = np.clip(s["median"], 0.02, 0.98)
    # exposure in linear: bring median encoded luma toward 0.45, but never push the brightest 5% of pixels past ~0.97
    # (chasing the median alone clipped 30-47% of pixels on sunsets/night scenes in the hard-case benchmark)
    target_lin, cur_lin = 0.45 ** 2.2, med ** 2.2
    want = float(np.log2(target_lin / cur_lin))
    hi = float(np.percentile(x.max(-1), 95))
    cap = float(np.log2(0.97 ** 2.2 / max(hi ** 2.2, 1e-4)))
    r["exposure"] = float(np.clip(min(want, cap), -2, 2)) * 0.9
    unmet = max(want - cap, 0.0)  # stops we wanted but highlights did not allow: open the shadows instead
    # gray-world white balance, damped (skip if scene is strongly coloured)
    mr, mg, mb = s["mean_rgb"]
    r["temp"] = float(np.clip((mr - mb) / max(mg, 1e-3) * -0.6, -.5, .5))
    r["tint"] = float(np.clip((mg - (mr + mb) / 2) / max(mg, 1e-3) * 0.5, -.3, .3))
    r["blacks"] = float(np.clip(-s["black"] * 4 + 0.05, -.4, .2))
    r["whites"] = float(np.clip((0.97 - s["white"]) * 2, -.3, .3))
    r["highlights"] = -0.15 if s["clip_hi"] > .02 or unmet > 0.3 else 0.0
    r["shadows"] = float(np.clip((0.2 if s["p5"] < 0.06 else 0.0) + 0.15 * unmet, 0, 0.55))
    r["contrast"] = 0.2
    r["vibrance"] = 0.25
    r["saturation"] = 0.05
    r["rolloff"] = 0.3
    return sanitize(r)


if __name__ == "__main__":
    img = np.random.default_rng(0).random((32, 32, 3), dtype=np.float32) * 0.3
    for n in LOOKS:
        assert grade(img, look(n)).shape == img.shape
    a = auto_grade(img)
    assert grade(img, a).mean() > img.mean(), "auto-grade should brighten a dark frame"
    print(f"ok: {len(LOOKS)} looks, auto-grade")
