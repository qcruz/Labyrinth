from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch
from src.environments import sandbox as sb
from src.environments.sandbox_games import generate_connect4, continue_connect4
from src.tools import public_search as public
from src.tools.python_runner import run_python
from src.world_model import TokenGraphWorldModel
from scripts.sandbox_progress import summarize
from scripts.autonomy_trial import guided
from scripts import train_incremental as trainer


class Study(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.e=sb.SandboxEnv(max_rounds=18)
        self.e.notes_path=Path(temp.name)/"notes"
        self.e.online_search=False
        self.w=TokenGraphWorldModel()
        self.w.enable_shutter()
        self.e.set_tools(self.w,teach_controls=False)

    def start(self,*pages):
        self.e._page_sequence=list(pages)
        self.e.reset()

    def act(self,draft="",action="submit"):
        if draft is not None:
            self.e.string_buffer=draft.split()
        self.e._refresh_options()
        return self.e.step(self.e.options.index("«"+action+"»"))[3]["visit"]["io"]

    def test_gallery(self):
        self.start(sb.GALLERY,sb.LISTENING)
        self.assertEqual(len(self.e.image_buffer),8)
        self.assertIn("«imageRow»", self.e.options)
        self.assertEqual(len(self.act(action="skip")["image_rows"]),8)
        self.assertIsNotNone(self.e.audio_buffer)

    def test_deadline(self):
        import time
        import signal
        saved = signal.getsignal(signal.SIGALRM)
        with self.assertRaises(TimeoutError):
            with public.deadline(.02):
                time.sleep(.1)
        self.assertEqual(signal.getsignal(signal.SIGALRM),saved)

    def test_recall(self):
        from scripts.passage_recall import measure
        steps = [dict(io=dict(lookup="opened",document="123",response="one two three four five six banana"))]
        root = self.e.notes_path.parent
        def probe(panel):
            return {q["id"]:(True,True,True,True) for q in panel}
        with patch("src.tools.corpus_sources.passages",return_value=[]):
            report = measure(steps,root,25,25,probe,probe)
            self.assertEqual(list(report["opened"].values()),[[True,True]])
            folder = root/"data/sandbox_snapshots"
            folder.mkdir(parents=True)
            (folder/"index.json").write_text(json.dumps([dict(filename="first",epoch=25)]))
            (folder/"first").write_text(json.dumps(dict(steps=steps,summary=dict(comparison=dict(applied=True,reading=report)))))
            self.assertEqual(measure([],root,50,25,probe,probe)["delayed"],report["opened"])
            self.assertEqual(measure([],root,75,25,probe,probe),{})

    def test_library(self):
        self.start(sb.LIBRARY,sb.PYTHON)
        found=self.act("Python")
        self.assertIn("Python",found["results"][0])
        self.assertEqual(list(self.e.option_slots),found["results"])
        io=self.act()
        self.assertEqual(io["source_type"],"book")
        self.assertEqual(self.e.option_slots,())
        self.assertEqual(self.act(action="query_forward")["document"],io["document"])
        self.assertEqual(self.act("python","skip")["route"],"named")
        self.assertEqual(self.act("print(8+4)")["response"],"12")

    def test_lookup(self):
        self.e._catalog["Wikipedia Spring"]=("wikipedia","spring follows winter".split())
        self.start(sb.WIKIPEDIA,sb.HOME)
        self.assertIn("Wikipedia Spring",self.act("search Spring")["results"])
        self.assertEqual(self.act("Wikipedia Spring")["response"],"spring follows winter")
        self.assertEqual(self.act("noSuchWord398")["lookup"],"miss")
        self.act(action="skip")
        self.assertFalse(self.e._reading_tokens)

    @patch("src.tools.public_search.fetch")
    def test_search(self,fetch):
        self.e.online_search=True
        self.start(sb.WEB,sb.WIKIPEDIA)
        fetch.side_effect=['<a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fintro">Tutorial</a>',
                  '<script>secret()</script><p>One two three</p>',json.dumps({"query":{"search":[{"title":"Earth"}]}}),json.dumps({"query":{"pages":[{"extract":"Planet"}]}})]
        self.assertIn("Tutorial",self.act("search tutorial")["results"])
        self.assertEqual(self.act()["response"],"One two three")
        self.assertIn("«webNext»",self.e.options)
        self.act("wikipedia","skip")
        self.assertIn("Earth",self.act("search Earth")["results"])
        self.assertEqual(self.act()["response"],"Planet")
        self.assertEqual(self.act("search again")["network"],"offline_or_limit")
        self.assertEqual(fetch.call_count,4)

    @patch("src.tools.public_search.fetch",side_effect=TimeoutError)
    def test_network_limits(self,fetch):
        self.e.online_search=True
        self.start(sb.WEB)
        self.assertEqual(self.act("search a@b")["network"],"local_only")
        self.assertEqual(self.act("search Python")["network"],"unavailable")
        self.assertEqual(fetch.call_count,1)

    def test_private(self):
        for addr in ["http://example.org","https://foo@host.org","https://localhost","https://site.com:5000"]:
            with self.assertRaises(ValueError):
                public.public_url(addr)
        with patch("socket.getaddrinfo",return_value=[(0,0,0,"",("127.0.0.1",443))]):
            with self.assertRaises(ValueError):
                public.fetch("https://example.org",1)

    def test_note(self):
        self.start(sb.WRITING,sb.HOME)
        original=self.act("first note")
        self.act("writing","skip")
        self.assertEqual(self.act("edit")["note"],"opened")
        self.assertEqual(self.e.string_buffer,["first","note"])
        io=self.act("second draft")
        self.assertEqual(io["parent"],original["note_id"])
        self.assertTrue(io["changed"])

    @patch("src.tools.local_chat.reply",return_value=("ok","done"))
    def test_conversation(self,reply):
        self.start(sb.CONVERSE,sb.HOME)
        self.act("hello")
        self.act(action="skip")
        self.act(action="skip")
        self.assertTrue(self.act("why")["follow_up"])
        self.e.reset()
        self.assertFalse(self.e._conversation)

    def test_game(self):
        board=[[0]*7 for _ in range(6)]
        with patch.object(sb,"generate_game",return_value=generate_connect4(board)):
            self.start(sb.GAME,sb.WRITING)
            self.assertEqual(self.act()["match"],"playing")
            self.act("game","skip")
            self.assertEqual(sum(v!=0 for row in self.e._page_content["board"] for v in row),2)
        board[-1][:3]=[1,1,1]
        self.assertEqual(continue_connect4(board,"4"),(None,"win"))

    def test_report(self):
        steps=[dict(executed="submit",page="game",round=0,io={"forced":True,"game_result":"correct"}),
               dict(executed="submit",page="game",round=1,io={"game_result":"incorrect"})]
        result=summarize([dict(epoch=1,steps=steps,summary={"comparison":{"delta_pp":0}})])
        self.assertEqual(result["counts"]["chosen_correct"],0)
        self.assertEqual(result["counts"]["forced_correct"],1)

    def test_guided(self):
        model=trainer.build_an(self.w)
        guided(model,self.w,None,None,[dict(id="x",answer="4",context_tokens=["2","+","2"])])

    def test_examples(self):
        data=json.loads((Path(__file__).resolve().parents[1]/"data/coding/pilot.json").read_text())
        examples=[q for q in data["questions"] if q["source"]=="original_python"]
        self.assertEqual(len(examples),48)
        for q in examples:
            code=" ".join(q["context_tokens"][2:-1]).replace(" \n ","\n")
            self.assertEqual(run_python(code),("ok",q["answer"]),code)
