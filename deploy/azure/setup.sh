#!/usr/bin/env bash
# One-time Azure setup for the scoring API. Run it once, by hand, after `az login`:
#
#   bash deploy/azure/setup.sh
#
# It creates, in one resource group:
#   - a Container Apps environment with no log destination (Log Analytics would bill)
#   - the container app, pulling the public image from ghcr.io, scale 0 to 1, 0.25 vCPU / 0.5 GiB
#   - an Entra app registration with a federated credential for this repository's main branch,
#     so GitHub Actions reaches Azure through OIDC with no client secret
#   - a Contributor role assignment for that app on this resource group only
#
# Cost: the consumption plan grants 180,000 vCPU-seconds, 360,000 GiB-seconds and 2 million
# requests per subscription per month for free. At 0.25 vCPU and 0.5 GiB that is about
# 200 hours of running time a month, and the app runs only while it serves requests.
# Entra app registrations, role assignments and ghcr.io public images cost nothing.
#
# Prerequisites: the Azure CLI, an Azure for Students subscription selected with
# `az account set`, and the image ghcr.io/dbechrakis/hotel-cancellation-api:latest
# already pushed by the deploy workflow and set to public.
set -euo pipefail
export MSYS_NO_PATHCONV=1  # stop Git Bash on Windows rewriting /subscriptions/... as a file path

REPO="dbechrakis/hotel-booking-cancellation-ml"
IMAGE="ghcr.io/dbechrakis/hotel-cancellation-api:latest"
# Azure for Students allows only some regions (germanywestcentral, spaincentral, italynorth,
# belgiumcentral, francecentral at the time of writing). westeurope is refused.
LOCATION="${LOCATION:-germanywestcentral}"
RESOURCE_GROUP="hotel-api-rg"
ENVIRONMENT="hotel-api-env"
APP="hotel-cancellation-api"
APP_REGISTRATION="github-hotel-api-deploy"

echo "Subscription: $(az account show --query name -o tsv)"
az extension add --name containerapp --upgrade --only-show-errors
az provider register --namespace Microsoft.App --wait

echo "Creating the resource group, environment and container app in $LOCATION"
az group create --name "$RESOURCE_GROUP" --location "$LOCATION" -o none
az containerapp env create --name "$ENVIRONMENT" --resource-group "$RESOURCE_GROUP" \
  --location "$LOCATION" --logs-destination none -o none
az containerapp create --name "$APP" --resource-group "$RESOURCE_GROUP" \
  --environment "$ENVIRONMENT" --image "$IMAGE" \
  --ingress external --target-port 8000 \
  --min-replicas 0 --max-replicas 1 --cpu 0.25 --memory 0.5Gi -o none

echo "Creating the app registration GitHub Actions signs in as"
# GitHub's OIDC subject names the owner and repository with their numeric IDs, for example
# repo:owner@123/name@456:ref:refs/heads/main. Read the IDs from the public API.
read -r OWNER_ID REPO_ID < <(curl -fsS "https://api.github.com/repos/$REPO" | python -c "import json, sys; d = json.load(sys.stdin); print(d['owner']['id'], d['id'])")
SUBJECT="repo:${REPO%%/*}@$OWNER_ID/${REPO#*/}@$REPO_ID:ref:refs/heads/main"
CLIENT_ID=$(az ad app create --display-name "$APP_REGISTRATION" --query appId -o tsv)
PRINCIPAL_ID=$(az ad sp create --id "$CLIENT_ID" --query id -o tsv)
az ad app federated-credential create --id "$CLIENT_ID" --parameters "{
  \"name\": \"github-main\",
  \"issuer\": \"https://token.actions.githubusercontent.com\",
  \"subject\": \"$SUBJECT\",
  \"audiences\": [\"api://AzureADTokenExchange\"]
}" -o none

SUBSCRIPTION_ID=$(az account show --query id -o tsv)
TENANT_ID=$(az account show --query tenantId -o tsv)
az role assignment create --assignee-object-id "$PRINCIPAL_ID" --assignee-principal-type ServicePrincipal \
  --role Contributor --scope "/subscriptions/$SUBSCRIPTION_ID/resourceGroups/$RESOURCE_GROUP" -o none

FQDN=$(az containerapp show --name "$APP" --resource-group "$RESOURCE_GROUP" \
  --query properties.configuration.ingress.fqdn -o tsv)

cat <<EOF

Done. Live URL: https://$FQDN/docs

Add these as GitHub repository variables (Settings > Secrets and variables > Actions > Variables).
They are identifiers, not secrets:
  AZURE_CLIENT_ID        $CLIENT_ID
  AZURE_TENANT_ID        $TENANT_ID
  AZURE_SUBSCRIPTION_ID  $SUBSCRIPTION_ID
EOF
