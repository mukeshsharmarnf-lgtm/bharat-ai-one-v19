# BHARAT AI ONE V19 — Render deployment package

This is a deployment adapter based on the uploaded `AI_Environment.ipynb` notebook. It preserves the V19 chat/command flow and makes the existing database paths configurable for Render. The original notebook is not modified.

## Included
- FastAPI API: `GET /health`, `POST /chat`
- Minimal browser chat UI at `/`
- OpenRouter credentials read only from environment variables
- Memory and knowledge JSON files in `data/`
- Render Blueprint in `render.yaml` (uses a paid Starter web service plus a 1 GB persistent disk)

## Deploy
1. Create a **private** GitHub repository and upload the contents of this folder.
2. In Render, choose **New → Blueprint**, connect that repository, and review the service/disk configuration.
3. Set `OPENROUTER_API_KEY_V13` in Render's Environment settings. Never put the key in GitHub or this README.
4. Deploy, then test `/health` and the website root URL.

`DATA_DIR=/var/data` is configured for the Render persistent disk. The Blueprint `initialDeployHook` copies the supplied JSON files into the disk only when the destination files do not already exist. It never overwrites an existing database.

## Important feature scope
- `/help`, `/calc`, and normal AI chat are implemented.
- Notebook's `/research`, `/askdoc`, and `/speak` routes are intentionally reported as not enabled because the notebook itself says their legacy module signatures/dependencies were not verified.
- This package does not automatically write new personal-memory records; the notebook's memory-chat path also disables permanent memory writes.
- No API key is bundled.

## Render cost / persistence note

The Blueprint uses the paid Starter web service because Render persistent disks are not available on Free web services. Render currently lists Starter at $7/month and SSD disks at $0.25/GB/month; a 1 GB disk therefore adds about $0.25/month. Check the current dashboard pricing before approving. Free service deployments can be used only for a temporary test with non-persistent local files; do not rely on them to retain database changes.
