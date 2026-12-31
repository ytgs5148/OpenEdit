"""Native GTK window around the OpenEdit UI (WebKitGTK): python3 -m openedit.window <url>. Needs python-gobject + webkit2gtk-4.1."""
import sys
from pathlib import Path

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("WebKit2", "4.1")
from gi.repository import Gtk, WebKit2  # noqa: E402


def main(url):
    win = Gtk.Window(title="OpenEdit")
    win.set_default_size(420, 800)
    win.maximize()
    icon = Path(__file__).parent / "assets" / "icon.png"
    if icon.exists():
        win.set_icon_from_file(str(icon))
    view = WebKit2.WebView()
    s = view.get_settings()
    s.set_property("enable-webgl", True)
    s.set_property("enable-media-stream", False)
    s.set_property("hardware-acceleration-policy", WebKit2.HardwareAccelerationPolicy.NEVER)  # proot has no GPU; software is the stable path
    ctx = view.get_context()
    ctx.connect("download-started", lambda c, d: d.connect("decide-destination", lambda dl, name: (
        dl.set_destination("file://" + str(Path.home() / "Downloads" / name)), True)[1]))
    view.load_uri(url)
    win.add(view)
    win.connect("destroy", Gtk.main_quit)
    win.show_all()
    Gtk.main()


if __name__ == "__main__":
    main(sys.argv[1])
