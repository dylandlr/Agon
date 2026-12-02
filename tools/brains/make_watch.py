"""Make a playable watch build with survival settings switched on, without changing the game's defaults.
Usage: make_watch.py built/Agon.html out.html '{"pneed":1,"pfall":1,"prudFloor":0.12}' [biome seed]
With biome and seed, the page switches to that world once the game has loaded (same call the test runners make)."""
import json, sys
src, out, P = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
h = open(src, encoding='utf-8').read(); i = h.index('<script')
tag = "<script>window.AGON_P = Object.assign(" + json.dumps(P) + ", window.AGON_P || {}); /* watch build: survival settings on */"
if len(sys.argv) > 5:
    tag += ("(function w(){ const g = window.__agon; if (g && g.state && g.setWorld) setTimeout(() => g.setWorld(undefined, undefined, %s, %d), 300); else setTimeout(w, 200); })();" % (json.dumps(sys.argv[4]), int(sys.argv[5])))
tag += "</script>"
open(out, 'w', encoding='utf-8').write(h[:i] + tag + h[i:]); print('wrote', out)
