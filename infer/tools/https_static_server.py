#!/usr/bin/env python3
"""极简 HTTPS 静态文件服务器（自签名证书；供 Nano-WASM-GUI 等静态产物本地托管）。

浏览器 DeviceMotion/DeviceOrientation 传感器 API 要求安全上下文（HTTPS/localhost），
故 WASM 页面若想在手机上用姿态功能，需经 HTTPS 托管。

远端模型同源反代（2026-10-14，配合鹦鹉笼“远端模型”选项）：
  浏览器同源策略下，页面无法直接跨源 fetch 远端模型 API（该 API 不支持 CORS
  预检且不返回 Access-Control-Allow-Origin）。本服务把同源路径 /v1/* 反向代理到
  上游 API（环境变量 NANO_API_PROXY 指定上游地址，不写入本仓库），流式转发
  （SSE 逐块透传），WASM 侧 hal_net 以同源相对路径 /v1 访问（见 ui_llm.c）。
  上游可为 http://（内网模型服务）或 https://（公网 OpenAI 兼容端点）：
  HTTPS 上游的证书校验由本服务负责，浏览器侧始终只看到同源 HTTPS。

用法：
  python3 https_static_server.py [端口=9002] [目录=.]
  （TLS 握手在工作线程内完成且带超时：单个卡住的客户端不会拖死整个服务，见下方 TLSServer）
证书：默认使用 infer/bin/web_cert.pem + web_key.pem（tools/gen_web_cert.sh 生成，
SAN 含本机全部 IP）；环境变量 NANO_TLS_CERT / NANO_TLS_KEY 可覆盖。
"""
import gzip
import http.client
import http.server
import os
import ssl
import sys
from urllib.parse import urlsplit

HERE = os.path.dirname(os.path.abspath(__file__))
INFER_DIR = os.path.dirname(HERE)  # tools/ 的上一级（infer/）

port = int(sys.argv[1]) if len(sys.argv) > 1 else 9002
web_dir = sys.argv[2] if len(sys.argv) > 2 else "."

cert = os.environ.get("NANO_TLS_CERT", os.path.join(INFER_DIR, "bin", "web_cert.pem"))
key = os.environ.get("NANO_TLS_KEY", os.path.join(INFER_DIR, "bin", "web_key.pem"))

# 远端模型 API 反代（鹦鹉笼“远端模型”选项；同源路径 /v1/* → 上游）。
# 上游经环境变量 NANO_API_PROXY 指定（如 http://<内网API主机>:<端口>），不设默认值
# （源码不入库任何内网地址）；未设置时不启用反代（/v1/* 返回 503 提示）。
API_PROXY_UPSTREAM = os.environ.get("NANO_API_PROXY", "").rstrip("/")
# 可选：由服务端注入 API 密钥（App 配置第 3 行留空时用）。密钥就不必下发到前端。
API_PROXY_KEY = os.environ.get("NANO_API_KEY", "")
API_PROXY_PREFIX = "/v1/"

# 反代时透传的请求头（其余请求头不属于业务语义，丢弃以免混淆上游）
API_PROXY_PASS_HEADERS = ("content-type", "accept", "authorization", "user-agent")
# 反代响应中不透传的头（逐跳/长度相关，由本服务重新决定）
API_PROXY_DROP_HEADERS = ("transfer-encoding", "content-length", "connection", "keep-alive", "server", "date")

# ---------------- gzip 压缩（节约流量，WASM 产物收益最大） ----------------
# 只对**文本/可压类**产物压缩（.bin 模型权重、.wav/.mp3 音频、png 本就不压，既无收益又
# 会把 GB 级文件读进内存）：实测 llos_gui.wasm 5.8MB→3.6MB、dict/ecdict.csv 8.1MB→3.5MB、
# llos_gui.js 105KB→28KB、index.html 97KB→34KB。
# 压缩在**内存里整体完成**，因此 Content-Length 照旧可用（=压缩后长度）：页面下载进度条靠它
# 算百分比（webgui/loader.js 的 nanoFetchWithProgress）；压缩后反而更大则原样发送。
# 关闭开关：环境变量 NANO_GZIP=0。
GZIP_ENABLE = os.environ.get("NANO_GZIP", "1").strip().lower() not in ("0", "off", "false", "no")
GZIP_LEVEL = 6
GZIP_MIN_SIZE = 1024                 # 小于 1KB 不值得压（头开销 + CPU）
GZIP_MAX_SIZE = 16 * 1024 * 1024     # 超过 16MB 不压（不读进内存）
GZIP_EXTS = frozenset({
    ".html", ".htm", ".css", ".js", ".mjs", ".json", ".map", ".wasm",
    ".txt", ".md", ".csv", ".tsv", ".scm", ".b64", ".svg", ".xml", ".idx",
})


class Handler(http.server.SimpleHTTPRequestHandler):
    # .wasm 必须带 application/wasm（WebAssembly.instantiateStreaming 的 MIME 要求）
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".wasm": "application/wasm",
        ".data": "application/octet-stream",
    }

    def end_headers(self):
        # 禁用缓存：开发/迭代期浏览器（尤其手机 Chrome）会缓存旧版 wasm/js 导致改动不生效
        self.send_header("Cache-Control", "no-store, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        # gzip：内容编码 + 让缓存/中间层按 Accept-Encoding 区分（可压类型一律带 Vary）
        if self._gz is not None:
            self.send_header("Content-Encoding", "gzip")
            # Content-Length 报的是**压缩后**的线缆长度，而浏览器 fetch 的 body 流读到的是
            # **解压后**的字节。页面下载进度条要的是后者，故另给一个头（webgui/loader.js 用）
            self.send_header("X-Uncompressed-Length", str(self._gz_raw_len))
        if self._gz_eligible:
            self.send_header("Vary", "Accept-Encoding")
        super().end_headers()

    def __init__(self, *args, **kwargs):
        # 注意：基类 __init__ 里就跑完了整个请求（setup/handle/finish），故状态必须先置好
        self._gz = None            # 压缩后的响应体（None = 本次不压缩，见 _gzip_prepare）
        self._gz_raw_len = 0       # 压缩前长度（随 X-Uncompressed-Length 下发，供进度条用）
        self._gz_eligible = False  # 本次响应是否属于可压类型（决定 Vary: Accept-Encoding）
        super().__init__(*args, directory=web_dir, **kwargs)

    # ---------------- gzip：协商 / 压缩 / 改写头部 ----------------
    def _client_accepts_gzip(self):
        for part in (self.headers.get("Accept-Encoding") or "").split(","):
            fields = part.strip().split(";")
            if fields[0].strip().lower() not in ("gzip", "x-gzip"):
                continue
            q = 1.0
            for f in fields[1:]:
                k, _, v = f.partition("=")
                if k.strip().lower() == "q":
                    try:
                        q = float(v.strip())
                    except ValueError:
                        q = 0.0
            if q > 0:
                return True
        return False

    def _gzip_prepare(self):
        """决定本次 GET/HEAD 是否压缩：命中则把整份压缩结果放进 self._gz。"""
        self._gz = None
        self._gz_raw_len = 0
        self._gz_eligible = False
        if not GZIP_ENABLE:
            return
        path = self.translate_path(self.path)
        if os.path.isdir(path):
            # 与基类的 send_head 对齐：无尾斜杠 → 基类回 301（body 极小，不压）；
            # 有尾斜杠 → 基类改用 index.html/index.htm（首页 97KB，值得压）或现生成目录列表
            if not urlsplit(self.path).path.endswith("/"):
                return
            for name in ("index.html", "index.htm"):
                cand = os.path.join(path, name)
                if os.path.isfile(cand):
                    path = cand
                    break
            else:
                return
        if os.path.splitext(path)[1].lower() not in GZIP_EXTS:
            return
        try:
            size = os.stat(path).st_size
        except OSError:
            return                       # 交给基类去回 404
        if size < GZIP_MIN_SIZE or size > GZIP_MAX_SIZE:
            return
        self._gz_eligible = True
        if not self._client_accepts_gzip():
            return
        try:
            with open(path, "rb") as f:
                raw = f.read()
        except OSError:
            return
        body = gzip.compress(raw, GZIP_LEVEL, mtime=0)  # mtime=0：输出确定，便于回归比对
        if len(body) >= size:
            return                       # 已是压缩数据：原样发，别做无用功
        self._gz = body
        self._gz_raw_len = size

    def send_head(self):
        self._gzip_prepare()
        return super().send_head()

    def send_header(self, keyword, value):
        # 压缩后长度变了：Content-Length 改报压缩后长度（下载进度条依赖它）
        if self._gz is not None and keyword.lower() == "content-length":
            value = str(len(self._gz))
        super().send_header(keyword, value)

    def copyfile(self, source, outputfile):
        if self._gz is None:
            return super().copyfile(source, outputfile)
        try:
            outputfile.write(self._gz)   # 已整体压好，一次写出
        finally:
            source.close()

    def log_message(self, fmt, *args):  # 精简日志
        sys.stderr.write("[https-static] %s - %s\n" % (self.address_string(), fmt % args))

    # ---------------- 远端模型 API 同源反代 ----------------
    def _is_api_proxy(self):
        return self.path.startswith(API_PROXY_PREFIX)

    def _api_proxy_request(self, method):
        if not API_PROXY_UPSTREAM:
            self.send_error(503, "API proxy not configured (set NANO_API_PROXY)")
            return
        parts = urlsplit(self.path)
        upstream = urlsplit(API_PROXY_UPSTREAM)
        host = upstream.hostname or "127.0.0.1"
        is_tls = (upstream.scheme or "http").lower() == "https"
        port_up = upstream.port or (443 if is_tls else 80)
        # 同源前缀与上游路径前缀一致（/v1/* 原样转发；上游 API base 即含 /v1）
        target_path = parts.path
        if parts.query:
            target_path += "?" + parts.query

        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length > 0 else None

        try:
            if is_tls:
                conn = http.client.HTTPSConnection(host, port_up, timeout=300,
                                                   context=ssl.create_default_context())
            else:
                conn = http.client.HTTPConnection(host, port_up, timeout=300)
            conn.putrequest(method, target_path, skip_host=True, skip_accept_encoding=True)
            conn.putheader("Host", f"{host}:{port_up}")
            has_auth = False
            for hk, hv in self.headers.items():
                if hk.lower() in API_PROXY_PASS_HEADERS:
                    if hk.lower() == "authorization":
                        has_auth = True
                    conn.putheader(hk, hv)
            if API_PROXY_KEY and not has_auth:
                conn.putheader("Authorization", f"Bearer {API_PROXY_KEY}")
            if body is not None:
                conn.putheader("Content-Length", str(len(body)))
            conn.endheaders()
            if body is not None:
                conn.send(body)
            resp = conn.getresponse()
        except OSError as e:
            self.send_error(502, f"API proxy upstream unreachable: {e}")
            return

        self.send_response(resp.status)
        for hk, hv in resp.getheaders():
            if hk.lower() not in API_PROXY_DROP_HEADERS:
                self.send_header(hk, hv)
        self.send_header("Connection", "close")
        self.end_headers()
        # 流式透传（SSE 逐块转发，不缓冲整个响应）
        try:
            while True:
                chunk = resp.read(4096)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass  # 客户端提前断开（页面刷新/中止推理），属正常
        finally:
            conn.close()

    def do_GET(self):
        if self._is_api_proxy():
            return self._api_proxy_request("GET")
        return super().do_GET()

    def do_POST(self):
        if self._is_api_proxy():
            return self._api_proxy_request("POST")
        self.send_error(404)


class TLSServer(http.server.ThreadingHTTPServer):
    """TLS 握手放在**每连接的工作线程**里做，绝不占用 accept 循环。

    坑（2026-12-01 实测被卡死过一次）：以前是 `httpd.socket = ctx.wrap_socket(httpd.socket)`，
    即把**监听 socket** 包成 SSL。`ssl.SSLSocket.accept()` 会先在自己内部（同步）完成握手
    才返回对端 socket，即 `wrap_socket(..., do_handshake_on_connect=True)`——于是握手发生在
    `BaseServer._handle_request_noblock()` 里，也就是**主线程的 accept 循环中**，ThreadingMixIn
    根本没机会把活派给工作线程。只要有客户端连上却不把握手做完，整个服务就停摆：
      - 手机切 Wi-Fi / 休眠、丢包链路：ServerHello 一直重传（RTO 退避到 26s），线程卡在 recv；
      - 用 http:// 打 https 端口、扫端口的脚本、半开连接：同样卡住。
    停摆期间内核 accept 队列（默认 backlog=5）被塞满，新连接的 SYN 直接丢弃——
    浏览器 / curl 就停在 "Trying <ip>:9002..." 无限等待（curl 报 000），服务看起来是"死了"。

    修法：监听 socket 保持明文，`get_request()` 拿到裸 TCP 后由 `process_request()` 起的线程
    进 `finish_request()` 里再 wrap_socket；握手加超时（不完成就丢，不拖累别人）。
    """
    request_queue_size = 128       # 默认 5 太小，浏览器会并发开多条连接
    handshake_timeout = 10.0       # 单条连接握手超时（秒）

    def __init__(self, addr, handler, ssl_ctx):
        self.ssl_ctx = ssl_ctx
        super().__init__(addr, handler)

    def finish_request(self, request, client_address):
        try:
            request.settimeout(self.handshake_timeout)
            tls = self.ssl_ctx.wrap_socket(request, server_side=True)
        except (ssl.SSLError, OSError) as e:
            sys.stderr.write("[https-static] %s - TLS handshake failed: %s\n" % (client_address[0], e))
            return
        tls.settimeout(None)       # 之后按 HTTP 语义走（/v1 反代自带 300s 超时）
        super().finish_request(tls, client_address)


ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
ctx.load_cert_chain(certfile=cert, keyfile=key)
httpd = TLSServer(("0.0.0.0", port), Handler, ctx)
print(f"[https-static] serving {os.path.abspath(web_dir)} on https://0.0.0.0:{port}/ (cert={cert})")
if API_PROXY_KEY:
    print("[https-static] API key: injected server-side (NANO_API_KEY)")
print("[https-static] gzip: %s" % ("on (level %d)" % GZIP_LEVEL if GZIP_ENABLE else "off (NANO_GZIP=0)"))
if API_PROXY_UPSTREAM:
    print(f"[https-static] API proxy: /v1/ -> {API_PROXY_UPSTREAM}")
else:
    print("[https-static] API proxy disabled (set NANO_API_PROXY to enable /v1/ forwarding)")
httpd.serve_forever()
