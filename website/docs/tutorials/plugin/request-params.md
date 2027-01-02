---
title: Request Parameters
description: request_params is a route-local plugin that validates and trims OpenAI Chat Completions request bodies before they are forwarded to backends.
---

# Request Parameters

## Overview

`request_params` is a route-local plugin that validates and trims OpenAI Chat Completions request bodies before they are forwarded to backends.

## Key Advantages

- Caps expensive parameters (`max_tokens`, `n`) per route.
- Blocks sensitive parameters such as `logprobs` / `top_logprobs` for tiers that should not expose token distributions.
- Can remove a client `prompt_cache_key` with `blocked_params: [prompt_cache_key]` before backend dispatch.
- Can remove `min_p` and `logit_bias` with `blocked_params: [min_p, logit_bias]` when every backend of a route rejects them, as vLLM does with speculative decoding. To remove them for one model only, list them in [its `unsupported_capabilities`](../../installation/protocol-compatibility#sampling-controls-a-backend-rejects). An optional sampling control a backend's API cannot carry, such as `seed` toward Messages, needs neither: the Router [leaves it out for that backend](../../installation/protocol-compatibility#optional-sampling-controls).

## What Problem Does It Solve?

Model routing can restrict which backend serves a request, but clients can still amplify cost or extract logits via request parameters. This plugin enforces per-decision limits on the request body after a decision matches.

## When to Use

- a tier or route must not request logprobs or multiple completions
- you need a hard ceiling on `max_tokens` or `n` independent of client input

## Configuration

Add the plugin under `recipes[].decisions[].plugins`:

```yaml
plugins:
  - type: request_params
    configuration:
      blocked_params:
        - logprobs
        - top_logprobs
      max_tokens_limit: 500
      max_n: 1
```

In DSL, the same plugin can appear as:

```dsl
PLUGIN request_params {
  blocked_params: ["logprobs", "top_logprobs"]
  max_tokens_limit: 500
  max_n: 1
}
```

`max_tokens_limit` bounds the whole output, thinking included. When it lowers
`max_tokens` to or below an Anthropic `thinking.budget_tokens`, the budget drops
to one token below the cap. Anthropic needs a budget of at least 1024, so an
Anthropic route capped at 1024 or less still refuses a thinking budget.

`blocked_params` cannot include `stream`. The Router streams the answer exactly
when the client asks for a stream, so a configuration that lists it fails at
load.

This plugin enforces a bounded set of OpenAI Chat Completions fields. It is not
a general JSON-schema firewall and does not authorize a caller. The Router
already refuses a request field the client's wire format does not declare, so
the plugin has no `strip_unknown`: a configuration that still sets it fails at
load with a one-line hint, and `vllm-sr config migrate` deletes it. See a
complete example:
[`config/fragments/plugin/request-params/budget-tier.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/plugin/request-params/budget-tier.yaml).

## Operator-Configured `service_tier` and vLLM `priority`

Decisions (or `global.plugins` on passthrough routes) can mark traffic with two
operator-only dispatch controls:

```yaml
plugins:
  - type: request_params
    configuration:
      default_service_tier: flex
      default_priority: 10
```

- `default_service_tier`: a non-empty provider processing tier string other than
  `auto` or `default` (each provider defines its own values, such as `flex` or
  `priority`).
- `default_priority`: a 32-bit signed integer (`int32`) scheduling priority for
  vLLM backends running `--scheduling-policy priority` (lower values are served
  earlier).

Both fields are named after the wire parameters they set and are distinct from a
decision's own routing `priority` and `tier` fields.

Each attempt sends these fields **only** to Chat Completions or Responses models
that opt in under `providers.models[]`:

```yaml
providers:
  models:
    - name: hosted-flex-model
      service_tiers: [flex, priority]
    - name: local-vllm-priority
      priority_scheduling: true
```

- A model receives `service_tier` only when its `service_tiers` list includes
  that value, and receives `priority` only when `priority_scheduling: true` is
  set. Otherwise the Router removes the field for that attempt and reports the
  omission in `x-vsr-warnings`.
- Messages backends never receive either field, and shadow copies and Looper
  internal calls never carry them.
- `x-vsr-skip-processing` forwards the request body untouched.
- Spend budgets, `x-vsr-cost`, and catalog pricing remain at standard catalog
  rates unless the upstream response reports `usage.total_cost`.
- A `flex` request that receives HTTP `429` falls back to the next candidate
  only if `429` is configured in the router's retriable status codes; each
  fallback attempt is filtered independently against that candidate's
  declarations.
- Client-sent `service_tier` and `priority` decoding is unchanged, and existing
  `allow_request_extension_fields: [priority]` configurations continue to work
  without duplicating `priority` in the upstream body.
- Neither field alters semantic cache keys or cached request representations.
