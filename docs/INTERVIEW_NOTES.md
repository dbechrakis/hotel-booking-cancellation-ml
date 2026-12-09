# Interview notes

These notes explain what was built in this project, why, and what was rejected. They are written so I can learn the project from them and defend each choice.

## Deployment

### What was built

The FastAPI scoring service runs on Azure Container Apps. The pieces are:

- **Image.** The Dockerfile builds a small Python 3.12 image with only the serving dependencies, the package and the three model artifacts (20 KB). It runs as a non-root user (uid 1000) on port 8000.
- **Registry.** GitHub Actions pushes the image to `ghcr.io/dbechrakis/hotel-cancellation-api`, tagged with the commit SHA and `latest`. The image carries the commit and the model version as labels.
- **Workflow.** `.github/workflows/deploy-azure.yml` runs when serving code or the model changes on `main`. It builds the image, starts it on the runner and runs the smoke test against it. Only then does it push. A second job signs in to Azure, points the Container App at the new image and runs the same smoke test against the live URL.
- **Smoke test.** `scripts/smoke_test.py` waits until `/health` reports the hash of the committed model, then scores the sample booking, checks that a booking with `country` gets a 422, and checks that `/monitoring` answers. The same script checks the local container and the live one.
- **One-time setup.** `deploy/azure/setup.sh` is run by hand once. It creates the resource group, the Container Apps environment, the app, and the identity GitHub Actions uses.

Live results, checked on 2026-12-09 against https://hotel-cancellation-api.orangepond-baf85580.germanywestcentral.azurecontainerapps.io:

- `/health` reports `a854c88febd4`, the hash of the committed artifact.
- The sample booking gets the same calibrated probability live and locally (0.3733). The risk score differs by 1e-16, which is floating point noise between two machines.
- A booking with `country` gets `422 extra_forbidden`, and `/monitoring` answers.
- The deploy workflow went green end to end on its second run.

### What went wrong on the way

- **Region policy.** Azure for Students only allows a few regions. West Europe was refused with `RequestDisallowedByAzure`. I read the allowed list from the subscription's policy assignment and moved to Germany West Central.
- **OIDC subject format.** The first deploy failed at sign-in with `AADSTS700213: No matching federated identity record`. GitHub now puts the numeric owner and repository IDs in the token subject, for example `repo:dbechrakis@280912195/hotel-booking-cancellation-ml@1326341235:ref:refs/heads/main`. The credential expected the old form without IDs. The log printed the subject GitHub sent, so the fix was to make the credential match it, and the setup script now builds that form from the public API.

### Why each choice was made

- **Azure Container Apps on the consumption plan.** It runs a normal container, scales to zero when idle and has a monthly free grant: 180,000 vCPU-seconds, 360,000 GiB-seconds and 2 million requests. At 0.25 vCPU and 0.5 GiB that is about 200 hours of running time a month. A portfolio API with little traffic stays far below it.
- **Azure for Students.** It needs no credit card. When the credit ends, the subscription is disabled unless I choose to move to pay as you go. So there is no path to a bill by accident.
- **ghcr.io for images.** Public images are free, and the workflow can push with the token GitHub gives every run. Azure Container Registry would add a monthly charge.
- **No Log Analytics.** The environment is created with `--logs-destination none`, because Log Analytics bills by data ingested. The service already writes one JSON line per score to stdout, and `/monitoring` serves the drift summary over HTTP.
- **OIDC instead of a client secret.** GitHub Actions asks GitHub for a short-lived token, and Azure trusts it only for this repository's `main` branch. No Azure password is stored in the repository, so there is nothing to leak or rotate.
- **Contributor on one resource group.** The deploy identity can change resources in `hotel-api-rg` and nothing else in the subscription.
- **Model baked into the image.** The model is 20 KB, and the image is versioned with it. A rollback is a rollback of the image. `/health` reports the first 12 characters of the artifact SHA-256, so the smoke test can prove which model is live.
- **Smoke test before push and after rollout.** A broken image never reaches the registry. A rollout that serves an old revision or the wrong model fails the job.

### What was rejected and why

- **Hugging Face Docker Space.** This was the first plan, and the workflow for it existed. Hugging Face now requires a paid plan (PRO, $9 a month) to create a Docker Space, even though CPU basic hardware is free. That breaks the zero cost rule, so the workflow, script and tests were removed.
- **Render free tier.** It sleeps after 15 minutes without traffic and has 512 MB of RAM. Its free tier page did not confirm Dockerfile deploys or whether a card is needed. Azure was already chosen for the other projects, so one platform is easier to explain.
- **Google Cloud Run.** It has a free tier, but it needs a billing account with a card, which can bill after the free amount.
- **Kubernetes or Terraform.** Too much for one container. One az CLI script that runs once is enough and easy to read.
- **Streamlit Community Cloud for the API.** It hosts the Streamlit app well, but it cannot serve a REST API.

### Monitoring fix: one worker

The image first ran two uvicorn workers. Each worker is its own process with its own drift window, so `/monitoring` showed the window of whichever worker answered. Right after a live score it reported 0 scored bookings. Locally, 5 scores followed by 8 `/monitoring` calls gave counts of 2 and 3, never 5. The image now runs one worker, and the same check gives 5 on every call. One worker also suits 0.25 vCPU. A shared store such as Redis would let several workers share one window, but it adds a service and a cost for no gain at this traffic.

### Questions an interviewer might ask

1. **How do you know the live service runs the model you validated?**
   `/health` returns the first 12 characters of the SHA-256 of the committed artifact. The deploy job fails unless the live value matches the hash in `artifacts/model_metadata.json`.

2. **What happens on the first request after the app has been idle?**
   The app scales to zero, so the first request starts a container. The request waits for it. On 2026-12-09, after the app had scaled to zero, the first `/health` call took 11.7 s and the next one 0.24 s. That is one measurement, not an average. This is the price of paying nothing while idle. A paid setup would keep one replica warm with min replicas 1.

3. **Why not store an Azure service principal secret in GitHub?**
   A secret can leak through a log or a fork and has to be rotated. With OIDC the workflow gets a token that lasts minutes and only works for this repository's `main` branch.

4. **How would you roll back a bad release?**
   Every image is tagged with its commit SHA. Point the Container App at the previous tag with `az containerapp update --image ...:<old-sha>`, or revert the commit and let the workflow redeploy.

5. **What does this deployment not do?**
   It has no authentication or rate limiting, and it keeps logs only on stdout. It does not measure outcomes, because cancellations are only known after the stay. Recall can only be checked later by joining the score log with outcomes. The drift window also lives in process memory, so it is lost on every restart and every scale to zero.
