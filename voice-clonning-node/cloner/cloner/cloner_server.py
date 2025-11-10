import uvicorn
from fastapi import FastAPI

from cloner.routes.route import TTSRoutes

app = FastAPI()
tts_routes = TTSRoutes()
app.include_router(tts_routes.router)


def main():
    uvicorn.run("cloner.cloner_server:app", host="0.0.0.0", port=8080, reload=True)


if __name__ == "__main__":
    main()
