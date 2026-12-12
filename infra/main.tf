# Free-Tier-Only Azure Infrastructure for Invoice & Expense Audit Agent
#
# Cost guardrails:
# 1. Azure AI Document Intelligence: sku_name = "F0" (Free tier: 500 pages/month, $0).
# 2. Azure Container Apps (Consumption): min_replicas = 0 (scales to zero when idle)
#    and smallest 0.25 vCPU / 0.5 GiB container, well within the monthly free grant
#    (180,000 vCPU-seconds, 360,000 GiB-seconds, 2M requests/month).
# 3. Log Analytics: daily_quota_gb = 0.1 to stay under the 5 GB/month free grant.

terraform {
  required_version = ">= 1.5.0"
  required_providers {
    azurerm = {
      source  = "hashicorp/azurerm"
      version = "~> 3.100"
    }
  }
}

provider "azurerm" {
  features {}
}

variable "location" {
  type    = string
  default = "centralindia"
}

variable "project_name" {
  type    = string
  default = "invoice-audit-agent"
}

resource "azurerm_resource_group" "main" {
  name     = "${var.project_name}-rg"
  location = var.location
}

# Azure AI Document Intelligence — F0 (Free Tier: 500 pages/month)
resource "azurerm_cognitive_account" "doc_intel" {
  name                = "${var.project_name}-docintel"
  location            = azurerm_resource_group.main.location
  resource_group_name = azurerm_resource_group.main.name
  kind                = "FormRecognizer"
  sku_name            = "F0"
}

# Log Analytics — capped at 0.1 GB/day to stay within 5 GB/month free grant
resource "azurerm_log_analytics_workspace" "logs" {
  name                = "${var.project_name}-logs"
  location            = azurerm_resource_group.main.location
  resource_group_name = azurerm_resource_group.main.name
  sku                 = "PerGB2018"
  retention_in_days   = 30
  daily_quota_gb      = 0.1
}

resource "azurerm_container_app_environment" "env" {
  name                       = "${var.project_name}-env"
  location                   = azurerm_resource_group.main.location
  resource_group_name        = azurerm_resource_group.main.name
  log_analytics_workspace_id = azurerm_log_analytics_workspace.logs.id
}

# Azure Container App — Consumption plan with scale-to-zero (min_replicas = 0)
resource "azurerm_container_app" "api" {
  name                         = "${var.project_name}-api"
  container_app_environment_id = azurerm_container_app_environment.env.id
  resource_group_name          = azurerm_resource_group.main.name
  revision_mode                = "Single"

  secret {
    name  = "doc-intel-key"
    value = azurerm_cognitive_account.doc_intel.primary_access_key
  }

  template {
    min_replicas = 0
    max_replicas = 1

    container {
      name   = "api"
      image  = "ghcr.io/your-org/invoice-audit-agent:latest"
      cpu    = 0.25
      memory = "0.5Gi"

      env {
        name  = "PDF_EXTRACTOR"
        value = "azure_doc_intel"
      }

      env {
        name  = "AZURE_DOC_INTEL_ENDPOINT"
        value = azurerm_cognitive_account.doc_intel.endpoint
      }

      env {
        name        = "AZURE_DOC_INTEL_KEY"
        secret_name = "doc-intel-key"
      }
    }
  }
}

output "doc_intelligence_endpoint" {
  description = "Azure AI Document Intelligence F0 endpoint"
  value       = azurerm_cognitive_account.doc_intel.endpoint
}

output "doc_intelligence_primary_key" {
  description = "Azure AI Document Intelligence F0 key"
  value       = azurerm_cognitive_account.doc_intel.primary_access_key
  sensitive   = true
}
