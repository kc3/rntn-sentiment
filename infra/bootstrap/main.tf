# One-time setup, run locally with your own AWS credentials:
#
#   cd infra/bootstrap && terraform init && terraform apply
#
# Creates the Terraform state bucket and the IAM role GitHub Actions assumes via OIDC.
# This stack keeps its own (tiny) state locally in infra/bootstrap/terraform.tfstate;
# it is git-ignored, so keep a copy somewhere safe or re-import if you lose it.

terraform {
  required_version = ">= 1.10"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }
}

provider "aws" {
  region = var.region
  default_tags {
    tags = {
      project    = "rntn-sentiment"
      managed-by = "terraform/bootstrap"
    }
  }
}

data "aws_caller_identity" "current" {}

locals {
  account_id   = data.aws_caller_identity.current.account_id
  state_bucket = coalesce(var.state_bucket_name, "tfstate-${local.account_id}-${var.region}")
  oidc_host    = "token.actions.githubusercontent.com"
  oidc_arn = var.create_github_oidc_provider ? aws_iam_openid_connect_provider.github[0].arn : (
    "arn:aws:iam::${local.account_id}:oidc-provider/${local.oidc_host}"
  )
}

# ---------------------------------------------------------------------------
# Terraform state bucket (shareable with other projects: one key per stack)
# ---------------------------------------------------------------------------

resource "aws_s3_bucket" "state" {
  bucket = local.state_bucket
  lifecycle {
    prevent_destroy = true
  }
}

resource "aws_s3_bucket_versioning" "state" {
  bucket = aws_s3_bucket.state.id
  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "state" {
  bucket = aws_s3_bucket.state.id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

resource "aws_s3_bucket_public_access_block" "state" {
  bucket                  = aws_s3_bucket.state.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

# ---------------------------------------------------------------------------
# GitHub Actions OIDC: no long-lived AWS keys in GitHub
# ---------------------------------------------------------------------------

resource "aws_iam_openid_connect_provider" "github" {
  count          = var.create_github_oidc_provider ? 1 : 0
  url            = "https://${local.oidc_host}"
  client_id_list = ["sts.amazonaws.com"]
}

data "aws_iam_policy_document" "trust" {
  statement {
    actions = ["sts:AssumeRoleWithWebIdentity"]
    principals {
      type        = "Federated"
      identifiers = [local.oidc_arn]
    }
    condition {
      test     = "StringEquals"
      variable = "${local.oidc_host}:aud"
      values   = ["sts.amazonaws.com"]
    }
    # Only the deploy job (GitHub environment "production") and main-branch CI may assume it.
    # GitHub now puts immutable owner/repo IDs in the subject
    # ("repo:kc3@3487529/rntn-sentiment@1485331743:..."); the name-only form is kept for
    # repos that still issue the legacy subject.
    condition {
      test     = "StringEquals"
      variable = "${local.oidc_host}:sub"
      values = flatten([
        for repo in compact([var.github_repository, var.github_repository_with_ids]) : [
          "repo:${repo}:environment:production",
          "repo:${repo}:ref:refs/heads/main",
        ]
      ])
    }
  }
}

resource "aws_iam_role" "deploy" {
  name                 = "${var.name}-github-deploy"
  assume_role_policy   = data.aws_iam_policy_document.trust.json
  max_session_duration = 3600
}

data "aws_iam_policy_document" "deploy" {
  statement {
    sid       = "TerraformState"
    actions   = ["s3:ListBucket", "s3:GetObject", "s3:PutObject", "s3:DeleteObject"]
    resources = [aws_s3_bucket.state.arn, "${aws_s3_bucket.state.arn}/${var.name}/*"]
  }

  statement {
    sid       = "EcrAuth"
    actions   = ["ecr:GetAuthorizationToken"]
    resources = ["*"]
  }

  statement {
    sid     = "AppResources"
    actions = ["ecr:*", "lambda:*", "logs:*"]
    resources = [
      "arn:aws:ecr:${var.region}:${local.account_id}:repository/${var.name}*",
      "arn:aws:lambda:${var.region}:${local.account_id}:function:${var.name}*",
      "arn:aws:logs:${var.region}:${local.account_id}:log-group:/aws/lambda/${var.name}*",
    ]
  }

  statement {
    sid       = "Describe"
    actions   = ["logs:DescribeLogGroups", "lambda:GetAccountSettings", "budgets:*", "cloudfront:*", "s3:ListAllMyBuckets"]
    resources = ["*"]
  }

  statement {
    sid       = "SiteBucket"
    actions   = ["s3:*"]
    resources = ["arn:aws:s3:::${var.name}-site-*", "arn:aws:s3:::${var.name}-site-*/*"]
  }

  statement {
    sid = "AppRoles"
    actions = [
      "iam:GetRole", "iam:CreateRole", "iam:DeleteRole", "iam:UpdateRole", "iam:TagRole", "iam:UntagRole",
      "iam:ListRolePolicies", "iam:ListAttachedRolePolicies", "iam:ListInstanceProfilesForRole",
      "iam:AttachRolePolicy", "iam:DetachRolePolicy", "iam:PutRolePolicy", "iam:GetRolePolicy",
      "iam:DeleteRolePolicy", "iam:PassRole", "iam:UpdateAssumeRolePolicy",
    ]
    resources = ["arn:aws:iam::${local.account_id}:role/${var.name}-lambda*"]
  }
}

resource "aws_iam_role_policy" "deploy" {
  name   = "deploy"
  role   = aws_iam_role.deploy.id
  policy = data.aws_iam_policy_document.deploy.json
}

# ---------------------------------------------------------------------------
# Account-wide cost backstop (catches untagged and hand-made resources)
# ---------------------------------------------------------------------------

resource "aws_budgets_budget" "account" {
  count        = var.alert_email == "" ? 0 : 1
  name         = "account-monthly"
  budget_type  = "COST"
  limit_amount = tostring(var.account_budget_usd)
  limit_unit   = "USD"
  time_unit    = "MONTHLY"

  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 80
    threshold_type             = "PERCENTAGE"
    notification_type          = "ACTUAL"
    subscriber_email_addresses = [var.alert_email]
  }

  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 100
    threshold_type             = "PERCENTAGE"
    notification_type          = "FORECASTED"
    subscriber_email_addresses = [var.alert_email]
  }
}
