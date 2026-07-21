---
title: Engineering Deployment Runbook
security_label: internal
allowed_roles: engineer, admin
---

# Engineering Deployment Runbook

Deployments run through the CI pipeline after two approvals.
Feature flags gate new functionality. Roll back with the previous release tag if
error rates exceed the threshold. Production access is restricted to on-call
engineers. Secrets are injected from the vault at runtime, never committed.
