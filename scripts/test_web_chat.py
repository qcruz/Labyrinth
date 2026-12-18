import json
import unittest
from unittest.mock import patch
from src.environments.sandbox import SandboxEnv, WEB, CONVERSE, WRITING
from src.tools import local_chat, web_encoder
from src.world_model import TokenGraphWorldModel


def act(env, name="submit"):
    return env.step(env.options.index("«"+name+"»"))[3]


class WebChat(unittest.TestCase):
    def start(self, pages):
        with patch('src.environments.sandbox.refresh_news_cache'):
            e = SandboxEnv(max_rounds=10)
            wm = TokenGraphWorldModel()
            wm.enable_shutter()
            e.set_tools(wm,teach_controls=False)
            e._page_sequence = pages
            e.reset()
        return e

    def test_archive(self):
        from src.utils.run_io import read_json_retry
        def config(path):
            if path.name == "config.json":
                return {"wm_feed_sources":{"web_archive":True, "web_pages":True}}
            return read_json_retry(path)
        with patch('src.utils.run_io.read_json_retry',side_effect=config):
            records = list(web_encoder.collection())
            self.assertEqual(len(records),8)
            self.assertEqual(len({raw for raw,_,_ in records}),8)
            e = self.start([WEB])
            seen = set()
            for _ in records:
                self.assertEqual(len(e.web_buffer),4096)
                self.assertEqual(e.option_slots,())
                step = act(e,"webNext")["visit"]["io"]
                self.assertEqual(step["response"],e.web_buffer[32:64].decode("utf8","replace"))
                self.assertNotIn(step["page_url"],e.get_initial_context())
                seen.add(step["page_url"])
                act(e)
            self.assertEqual(len(seen),8)
            self.assertEqual(web_encoder.seed(e._wm),32768)

    @patch("src.tools.local_chat.http.client.HTTPConnection")
    def test_conversation(self, connect):
        res = connect.return_value.getresponse.return_value
        res.status = 200
        res.read.return_value = json.dumps(dict(message=dict(role="assistant",content="hello 🌱"))).encode()
        e = self.start([CONVERSE, WRITING])
        for i in range(2):
            e.string_buffer = ["old"]
            act(e,"optionState")
            e.string_buffer = ["Hi",str(i)]
            result = act(e)
            self.assertEqual(result["tool_status"],"ollama_ok")
            self.assertEqual(result["visit"]["io"]["response"],"hello 🌱")
            self.assertTrue(e._wm._ctx_activation)
            self.assertEqual(e.string_buffer,[])
            self.assertEqual(e.option_slots,())
            self.assertEqual(e.round_num,0)
            self.assertEqual(connect.call_args.args,("127.0.0.1",11434))
            method,path,body,_ = connect.return_value.request.call_args.args
            self.assertEqual((method,path),("POST","/api/chat"))
            req=json.loads(body)
            self.assertFalse(req["stream"])
            self.assertEqual(req["messages"][-1]["content"],"Hi "+str(i))
            self.assertEqual(len(req["messages"]),1+2*i)
        act(e)
        self.assertEqual(e._current_page,WRITING)
        self.assertEqual(connect.call_count,2)
        self.assertFalse(e._page_content.get("history"))

    @patch("src.tools.local_chat.http.client.HTTPConnection")
    def test_offline(self, connect):
        connect.return_value.request.side_effect = TimeoutError
        e = self.start([CONVERSE])
        e.string_buffer=["unfinished"]
        e._steps_this_round=e.max_steps_per_round-1
        act(e,"clearText")
        connect.assert_not_called()
        for _ in range(2):
            e.string_buffer=["hello"]
            result=act(e)
            self.assertEqual(result["tool_status"],"ollama_timeout")
            self.assertNotIn("response",result["visit"]["io"])
        self.assertEqual(connect.call_count,1)
        self.assertEqual(e.round_num,3)
