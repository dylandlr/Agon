"""Optional LLM minds: nobody by default, only what an agent perceives, and failures fall back to the network."""
import http.server
import json
import sys
import threading
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import llm_world as L                                                          # noqa: E402
from lifesim import env as E                                                   # noqa: E402
from lifesim.config import EnvConfig                                           # noqa: E402

CFG = EnvConfig(grid_size=16, n_agents=3, skills=True)


def _state():
    s = E.reset(jax.random.PRNGKey(3), CFG)
    off = lambda an: an._replace(alive=jnp.zeros_like(an.alive))
    return s._replace(small=off(s.small), large=off(s.large), predators=off(s.predators))


def test_agents_are_chosen_explicitly_and_nobody_by_default():
    assert not L.parse_agents("none", 4).any() and not L.parse_agents("", 4).any()
    assert L.parse_agents("all", 4).all()
    assert L.parse_agents("0,2", 4).tolist() == [True, False, True, False]
    with pytest.raises(ValueError):
        L.parse_agents("9", 4)


def test_only_a_legal_act_is_accepted():
    legal = ["rest", "seek_water", "eat"]
    assert L.parse_act("seek_water", legal) == "seek_water"
    assert L.parse_act("I will seek_water now.", legal) == "seek_water"
    assert L.parse_act("Fly to the moon", legal) is None
    assert L.parse_act("sleep", legal) is None
    assert L.parse_act(None, legal) is None
    assert L.parse_act("unrest", legal) is None                    # not a part of another word


def test_the_words_follow_the_body_and_list_only_legal_acts():
    s = _state()
    s = s._replace(hydration=s.hydration.at[0].set(0.1))
    mask = np.asarray(E.action_mask(s, CFG))[0]
    text, legal = L.describe(s, CFG, 0, mask)
    assert "desperately thirsty" in text
    assert set(legal) == {E.ACTION_NAMES[a] for a in np.flatnonzero(mask)}


def test_a_predator_out_of_sight_is_not_mentioned_and_one_in_sight_is():
    s = _state()
    P = s.predators
    me = np.asarray(s.pos[0])
    mask = np.asarray(E.action_mask(s, CFG))[0]
    far = (me + np.asarray([0, CFG.view_radius + 2])) % 16
    if np.abs(far - me).max() <= CFG.view_radius:
        far = (me + np.asarray([CFG.view_radius + 2, 0])) % 16
    hidden = s._replace(predators=P._replace(alive=P.alive.at[0].set(True), pos=P.pos.at[0].set(jnp.asarray(far))))
    assert "animal" not in L.describe(hidden, CFG, 0, mask)[0]
    near = np.clip(me + np.asarray([0, 1]), 0, 15) if me[1] < 15 else me - np.asarray([0, 1])
    shown = s._replace(predators=P._replace(alive=P.alive.at[0].set(True), pos=P.pos.at[0].set(jnp.asarray(near))))
    assert "animal" in L.describe(shown, CFG, 0, mask)[0]


def test_nothing_says_whether_a_predator_is_resting():
    s = _state()
    P = s.predators
    near = np.asarray(s.pos[0]) + np.asarray([0, 1] if int(s.pos[0][1]) < 15 else [0, -1])
    mask = np.asarray(E.action_mask(s, CFG))[0]
    base = P._replace(alive=P.alive.at[0].set(True), pos=P.pos.at[0].set(jnp.asarray(near)))
    a = L.describe(s._replace(predators=base._replace(rest=base.rest.at[0].set(0))), CFG, 0, mask)[0]
    b = L.describe(s._replace(predators=base._replace(rest=base.rest.at[0].set(100))), CFG, 0, mask)[0]
    assert a == b


def test_mock_reads_the_words():
    p = "It is day. You are very thirsty, not hungry, rested and unhurt.\nYou see: nothing of note.\nActs you can do: rest, seek_water."
    assert L.MockBackend().ask([p]) == ["seek_water"]


class _Server(http.server.BaseHTTPRequestHandler):
    reply = "seek_water"
    status = 200
    seen = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Server.seen.append(body)
        self.send_response(_Server.status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"choices": [{"message": {"content": _Server.reply}}]}).encode())

    def log_message(self, *a):
        pass


@pytest.fixture
def server():
    _Server.seen, _Server.status, _Server.reply = [], 200, "seek_water"
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Server)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


def test_the_openai_style_backend_asks_and_reads_the_reply(server):
    assert L.OpenAIBackend(server, "m").ask(["a", "b"]) == ["seek_water", "seek_water"]
    assert _Server.seen[0]["model"] == "m" and _Server.seen[0]["messages"][1]["content"] in ("a", "b")


def test_a_server_error_or_nothing_listening_gives_none_not_a_crash(server):
    _Server.status = 500
    assert L.OpenAIBackend(server, "m").ask(["a"]) == [None]
    assert L.OpenAIBackend("http://127.0.0.1:9/v1", "m", timeout=1.0).ask(["a"]) == [None]
