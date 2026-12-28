"""A tiny stand-in for the WebArena Reddit site: log in, view a profile, edit the bio."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs

USER = "MarvelsGrantMan136"


class Site(BaseHTTPRequestHandler):
    bio = "Hello"

    def log_message(self, *_):
        pass

    def page(self, body):
        logged_in = "user=1" in self.headers.get("Cookie", "")
        nav = f'<a href="/user/{USER}">{USER}</a>' if logged_in else '<a href="/login">Log in</a>'
        html = f"<html><title>Postmill</title><body><nav><a href='/'>Home</a> <a href='/forums'>Forums</a> {nav}</nav>{body}</body></html>"
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        self.wfile.write(html.encode())

    def do_GET(self):
        if self.path == "/login":
            self.page('<form method="post"><label>Username <input name="u"></label>'
                      '<label>Password <input name="p" type="password"></label><button>Log in</button></form>')
        elif self.path == f"/user/{USER}":
            self.page(f'<h1>{USER}</h1><div class="user-bio__biography">{Site.bio}</div>'
                      f'<a href="/user/{USER}/edit_biography">Edit biography</a>')
        elif self.path.endswith("/edit_biography"):
            self.page(f'<form method="post"><label>Biography <textarea name="bio">{Site.bio}</textarea></label>'
                      "<button>Save</button></form>")
        else:
            self.page("<h1>Featured forums</h1><p>Nothing here yet.</p>")

    def do_POST(self):
        form = parse_qs(self.rfile.read(int(self.headers["Content-Length"])).decode())
        self.send_response(303)
        if self.path == "/login":
            self.send_header("Set-Cookie", "user=1; Path=/")
            self.send_header("Location", "/")
        else:
            type(self).bio = Site.bio = form["bio"][0]
            self.send_header("Location", f"/user/{USER}")
        self.end_headers()


def serve(port=0):
    return ThreadingHTTPServer(("127.0.0.1", port), Site)


if __name__ == "__main__":
    serve(9999).serve_forever()
