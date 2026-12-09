"""Static checks on the Azure deployment: the free-tier settings, OIDC and no stored secrets."""

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = (ROOT / ".github" / "workflows" / "deploy-azure.yml").read_text(encoding="utf-8")
SETUP = (ROOT / "deploy" / "azure" / "setup.sh").read_text(encoding="utf-8")


def setup_value(name: str) -> str:
    return re.search(rf'^{name}="([^"]+)"', SETUP, re.M).group(1)


def workflow_value(name: str) -> str:
    return re.search(rf"^  {name}: (\S+)", WORKFLOW, re.M).group(1)


class DeployAzureTests(unittest.TestCase):
    def test_workflow_and_setup_name_the_same_resources(self):
        self.assertEqual(setup_value("RESOURCE_GROUP"), workflow_value("RESOURCE_GROUP"))
        self.assertEqual(setup_value("APP"), workflow_value("APP_NAME"))
        self.assertEqual(setup_value("IMAGE"), workflow_value("IMAGE") + ":latest")

    def test_app_scales_to_zero_on_the_smallest_size_without_paid_logs(self):
        for flag in ["--min-replicas 0", "--max-replicas 1", "--cpu 0.25", "--memory 0.5Gi",
                     "--logs-destination none", "--target-port 8000"]:
            self.assertIn(flag, SETUP)

    def test_azure_is_reached_through_oidc_without_stored_secrets(self):
        self.assertIn("id-token: write", WORKFLOW)
        self.assertEqual(set(re.findall(r"secrets\.(\w+)", WORKFLOW)), {"GITHUB_TOKEN"})
        self.assertNotIn("client-secret", WORKFLOW)
        self.assertIn("api://AzureADTokenExchange", SETUP)
        self.assertIn('SUBJECT="repo:${REPO%%/*}@$OWNER_ID/${REPO#*/}@$REPO_ID:ref:refs/heads/main"', SETUP)
        self.assertIn('\\"subject\\": \\"$SUBJECT\\"', SETUP)

    def test_role_is_limited_to_the_resource_group(self):
        scope = re.search(r'--scope "([^"]+)"', SETUP).group(1)
        self.assertTrue(scope.endswith("/resourceGroups/$RESOURCE_GROUP"))

    def test_one_process_serves_so_monitoring_sees_every_score(self):
        # The drift window is in process memory: one worker on at most one replica keeps one window.
        dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn('"--workers", "1"]', dockerfile)
        self.assertIn("--max-replicas 1", SETUP)

    def test_live_check_runs_after_every_rollout(self):
        self.assertLess(WORKFLOW.index("az containerapp update"), WORKFLOW.index('smoke_test.py "https://$FQDN"'))


if __name__ == "__main__":
    unittest.main()
