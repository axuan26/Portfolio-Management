#!/usr/bin/env python3
"""Local presentation API: python serve_portfolio_api.py --port 8000
Frontend frameworks can POST JSON; a Python UI can import PortfolioService directly.
"""
import argparse
import json
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from portfolio_web_interface import PortfolioService


def create_server(service,host='127.0.0.1',port=8000,allowed_origins=()):
    origins=set(allowed_origins)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def _cors(self):
            origin=self.headers.get('Origin')
            if origin in origins:
                self.send_header('Access-Control-Allow-Origin',origin);self.send_header('Vary','Origin')
                self.send_header('Access-Control-Allow-Methods','GET, POST, OPTIONS')
                self.send_header('Access-Control-Allow-Headers','Content-Type')
        def _reply(self,status,body):
            data=json.dumps(body,ensure_ascii=False,allow_nan=False).encode()
            self.send_response(status);self._cors();self.send_header('Content-Type','application/json; charset=utf-8')
            self.send_header('Content-Length',str(len(data)));self.end_headers()
            try:self.wfile.write(data)
            except (BrokenPipeError,ConnectionResetError):pass
        def do_OPTIONS(self):
            self.send_response(204);self._cors();self.end_headers()
        def do_GET(self):
            pages={'/':'portfolio_demo.html','/demo.js':'portfolio_demo.js'}
            if self.path in pages:
                data=(Path(__file__).resolve().parent/'web_examples'/pages[self.path]).read_bytes()
                self.send_response(200)
                self.send_header('Content-Type','text/html; charset=utf-8' if self.path=='/' else 'application/javascript; charset=utf-8')
                self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data);return
            if self.path=='/health':return self._reply(200,{'status':'ok'})
            if self.path=='/api/meta':return self._reply(200,service.metadata())
            self._reply(404,{'error':'Unknown endpoint'})
        def do_POST(self):
            methods={'/api/calculate':service.calculate,'/api/backtest':service.run_backtest,'/api/project':service.project}
            if self.path not in methods:return self._reply(404,{'error':'Unknown endpoint'})
            try:
                if self.headers.get_content_type()!='application/json':raise ValueError('Content-Type must be application/json')
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=512000:raise ValueError('Request must contain 1 to 512000 bytes of JSON.')
                payload=json.loads(self.rfile.read(size).decode('utf-8'))
                if not isinstance(payload,dict):raise ValueError('Request body must be a JSON object.')
                result=methods[self.path](payload)
                self._reply(200,result)
            except (ValueError,TypeError,KeyError) as exc:self._reply(400,{'error':str(exc)})
            except Exception:self._reply(500,{'error':'模型计算失败，请检查服务端输入与依赖；不要将旧结果作为本次成功结果。'})
    return ThreadingHTTPServer((host,port),Handler)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host',default='127.0.0.1');parser.add_argument('--port',type=int,default=8000)
    parser.add_argument('--allow-origin',action='append',default=[],help='Frontend origin, e.g. http://localhost:5173')
    args=parser.parse_args();service=PortfolioService()
    server=create_server(service,args.host,args.port,args.allow_origin)
    print(f'Portfolio API ready: http://{args.host}:{server.server_address[1]}',flush=True)
    print('Demo: / | GET /api/meta | POST /api/calculate | POST /api/backtest | POST /api/project',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()

if __name__=='__main__':main()
