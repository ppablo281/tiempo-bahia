"""Arma una versión autocontenida de la app (fuente y datos embebidos)."""
import base64, sys
from pathlib import Path
root = Path(__file__).resolve().parent.parent
html = (root / "docs/index.html").read_text()
font = base64.b64encode((root / "docs/archivo.woff2").read_bytes()).decode()
data = '{"bb":' + (root / "docs/forecast.json").read_text() + ',"mh":' + (root / "docs/forecast-mh.json").read_text() + '}' 
html = html.replace('url("archivo.woff2")', f'url("data:font/woff2;base64,{font}")')
html = html.replace("/*__EMBED__*/", "window.__DEMO__=" + data + ";")
Path(sys.argv[1] if len(sys.argv) > 1 else "demo.html").write_text(html)
