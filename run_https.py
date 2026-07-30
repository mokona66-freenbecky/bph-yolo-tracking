"""
Lanzador HTTPS para web_app.py.

En Windows, el ProactorEventLoop (el loop por defecto de asyncio desde
Python 3.8) tiene un bug conocido al envolver sockets SSL/TLS 1.3: la
conexion se corta durante el handshake ("remote party requests
renegotiation" seguido de un reset). El SelectorEventLoop no tiene ese
problema, asi que lo forzamos aqui antes de arrancar uvicorn -- es el
workaround estandar para servir HTTPS con asyncio en Windows.

HTTPS es necesario para que el navegador del telefono permita
`getUserMedia` (acceso a camara): los navegadores solo lo autorizan en
un "contexto seguro" (HTTPS o localhost), nunca en HTTP plano sobre una
IP de red local.
"""
import asyncio
import sys

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "web_app:app",
        host="0.0.0.0",
        port=8050,
        ssl_keyfile="localhost-key.pem",
        ssl_certfile="localhost-cert.pem",
    )
