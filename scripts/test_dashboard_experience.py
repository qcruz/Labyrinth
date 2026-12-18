import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from dashboard import serve, experience


class Request:
    def __init__(self, request):
        self.request=request
        self.output=io.BytesIO()

    def makefile(self,*args):
        return io.BytesIO(self.request)

    def sendall(self,data):
        self.output.write(data)


def request(method, path, body=None, origin='http://127.0.0.1:8787'):
    content=json.dumps(body).encode()
    payload=(f'{method} {path} HTTP/1.0\r\nHost: 127.0.0.1:8787\r\nOrigin: {origin}\r\n'
             f'Content-Type: application/json\r\nContent-Length: {len(content)}\r\n\r\n')
    sock=Request(payload.encode()+content)
    serve.DashboardHandler(sock,('127.0.0.1',1234),None)
    return json.loads(sock.output.getvalue().split(b'\r\n\r\n',1)[1])


class DashboardTrials(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(experience,'TRIALS',self.root))
        self.enterContext(patch.object(experience,'JOB',None))
        self.folder=self.root/'example'
        self.folder.mkdir()
        (self.folder/'manifest.json').write_text(json.dumps(dict(epoch=4,shards=['part-0000.pt'],
            counts=dict(exact=2,policy=3,steps=6,scorer=4))))
        (self.folder/'source.pt').touch()
        (self.folder/'part-0000.pt').touch()

    def test_jobs(self):
        item=request('GET','/experience')['libraries'][0]
        self.assertTrue(item['ready'])
        self.assertEqual(item['exact'],2)
        settings=dict(action='fit',kind='policy',amount=2,library='example')
        with patch.object(experience.subprocess,'Popen') as spawn:
            spawn.return_value.poll.return_value=None
            self.assertTrue(request('POST','/experience',settings)['ok'])
            job=request('GET','/experience')['job']
            self.assertTrue(job['running'])
            self.assertIn('scripts.pretrain_experience',spawn.call_args.args[0])
            self.assertFalse(request('POST','/experience',settings)['ok'])
            self.assertTrue(request('POST','/experience',dict(action='cancel',name=job['name']))['ok'])
            spawn.return_value.terminate.assert_called_once()

    def test_rejections(self):
        with patch.object(experience.subprocess,'Popen') as spawn:
            for change in [dict(library='../outside'),dict(amount=0),dict(kind='other'),dict(amount=True)]:
                req=dict(action='fit',library='example',amount=1,kind='both')
                req.update(change)
                self.assertFalse(request('POST','/experience',req)['ok'])
            self.assertFalse(request('POST','/experience',dict(action='collect',amount=1),'https://other.test')['ok'])
            spawn.assert_not_called()

    def test_session(self):
        checkpoints=self.root/'checkpoints'
        checkpoints.mkdir()
        (checkpoints/'.dashboard-session').write_text('run-A')
        with patch.object(serve,'ROOT',str(self.root)),patch.object(serve,'_is_running') as running:
            running.return_value=True
            self.assertEqual(request('GET','/status')['session'],'run-A')
            running.return_value=False
            self.assertIsNone(request('GET','/status')['session'])
