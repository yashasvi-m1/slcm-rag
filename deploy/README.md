# Deploy the scholarship demo on one Linux server

Caddy serves the compiled React files and forwards `/api/*` to FastAPI. The Python container runs FastEmbed and uses `http://qdrant:6333` to reach Qdrant over the Compose network. Gemini runs externally and receives the question and the retrieved text. The only corpus in this deployment is the bundled synthetic scholarship guide.

```text
Browser → HTTPS → Caddy → React files
                    └── /api/* → FastAPI + FastEmbed → Qdrant
                                                    └→ Gemini API
```

## 1. Put the release in Git

On your computer, review the web app and deployment files. Commit them to a release branch and push that branch so the server can clone it. The example uses `scholarship-deploy` as the branch name. If you already committed and pushed these files, use the branch that contains your release.

```powershell
git switch -c scholarship-deploy
git add .dockerignore .env.example .gitignore README.md compose.yaml deploy backend frontend pyproject.toml uv.lock tests/test_web.py
git diff --cached --stat
git commit -m "Package the scholarship web demo for deployment"
git push -u origin scholarship-deploy
```

The top-level `.env` holds local secrets and is ignored by Git. The Docker build context includes the selected app files and scholarship fixture.

## 2. Prepare the server and DNS

Use an Ubuntu server with a public IPv4 address and SSH access. Install Docker Engine and the Compose plugin on that server using the official Ubuntu instructions. Use an account that can run Docker, or use `sudo` for the Docker commands if your setup requires it. [Docker installation on Ubuntu](https://docs.docker.com/engine/install/ubuntu/)

In your DNS provider's dashboard, add an **A record** for your chosen subdomain, such as `slcm.example.com`, pointing to the server's public IPv4 address. In your hosting provider's firewall, allow inbound TCP `80` and `443` and keep your administrative SSH access. Caddy uses the domain and these ports to obtain an HTTPS certificate. [Caddy automatic HTTPS](https://caddyserver.com/docs/automatic-https)

## 3. Configure the app on the server

SSH into the server and run the following, replacing `YOUR_REPOSITORY_URL` with a clone URL the server can access. On a private repository, configure Git access for the server first.

```bash
git clone --branch scholarship-deploy YOUR_REPOSITORY_URL slcm-rag
cd slcm-rag
test -e .env || install -m 600 deploy/production.env.example .env
```

Open `.env` in a server-side editor. Set `SLCM_SITE_ADDRESS` to your actual domain name, such as `slcm.example.com`, without an `http://` prefix. Leave `SLCM_BIND_ADDRESS=0.0.0.0` for the public Linux server. Fill in `GEMINI_API_KEY` with your key. Compose passes that key only to FastAPI. [Gemini API keys](https://ai.google.dev/gemini-api/docs/api-key)

## 4. Build and start the three services

From the server's repository directory, run:

```bash
docker compose config --quiet
docker compose up --build --detach --wait --wait-timeout 360
docker compose ps
```

Compose builds the React and FastAPI images and pulls Qdrant. It waits for Qdrant before starting FastAPI. FastAPI downloads or reuses the FastEmbed model and indexes the guide during startup. Once FastAPI is healthy, Caddy starts serving the site. The Qdrant data, FastEmbed model cache, and Caddy state are stored in named volumes. [Docker volumes](https://docs.docker.com/engine/storage/volumes/)

If startup times out or a service exits, check its logs. The first run needs outbound access for the model download, and questions need outbound access to Gemini.

```bash
docker compose logs --tail=100 qdrant api web
```

## 5. Verify it from outside the server

Open `https://slcm.example.com` using your actual domain. The sidebar should show **Gemini · FastEmbed · Qdrant**. Ask **Where do I submit a scholarship application?** and check for the student portal answer and **page 2** of the Synthetic Scholarship Guide.

The same checks can be run from a terminal with `curl`:

```bash
curl -fsS https://slcm.example.com/api/v1/health
curl -fsS https://slcm.example.com/api/v1/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"Where do I submit a scholarship application?"}'
```

The health response should show `{"status":"ok","mode":"gemini"}`. The answer response should contain `status: answered`, a page 2 source, and the Gemini and FastEmbed model names. In `docker compose ps`, `web` should be the only service with ports published on the host.

Anyone with access to the public site can submit questions. Requests use the configured Gemini project's quota, so check its usage before sharing the URL widely. [Gemini rate limits](https://ai.google.dev/gemini-api/docs/rate-limits)

## 6. Update the app

After pushing a tested change to the deployed branch, run these commands on the server:

```bash
git pull --ff-only
docker compose up --build --detach --wait --wait-timeout 360
```

Repeat the scholarship check at the public URL. Use `docker compose stop` to pause the services while keeping their data volumes. [Deploying with Compose](https://docs.docker.com/compose/how-tos/production/)
