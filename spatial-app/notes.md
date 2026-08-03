# VPA Platform — Meeting Notes

**Meeting:** VPA Platform — Coordinate, Plan, Finalize
**Date:** July 22, 2026
**Talking points covered:** Why, What, When (Who deferred — internal resource allocation)

---

## Summary

Discussed the business case and product positioning for the VPA platform across three client verticals: private real estate management, government, and construction (owners, consultants, contractors). Agreed that the existing temporal comparison pipeline is a strong technical foundation, and that the next phases of work should be shaped by client-facing pain points rather than purely by engineering scope.

The central finding from the conversation: the problem across all verticals is not that data is unavailable — it is that the data that does exist is not trusted, not structured, and does not reach the right people at the right time. The platform's job is to close that gap.

---

## Why

### Private real estate management companies

These companies are caught in a structural cost-quality trap. If they raise quality standards, labour costs go up. If they reduce labour costs to stay competitive, worker bandwidth drops and quality suffers. If quality drops, legal exposure increases — building defects, safety violations, and non-compliance with codes carry real financial consequences. There is no obvious way out of this trade-off using more headcount.

What these companies are actually looking for is a way to increase what each person can verify and document without increasing the number of people doing it. Beyond the operational case, there is a reputational one: firms that can demonstrate they have automated monitoring in their workflows are differentiated from competitors who still rely on manual walk-throughs and handwritten reports. Early adoption is itself a selling point to property developers and investors.

### Government clients

Government procurement and oversight operates under different incentives. Cost reduction is secondary; accountability is primary. A government body commissioning construction work cannot always have qualified engineers on site continuously. What they need is a verifiable, tamper-evident secondary layer that confirms the work they are paying for is actually being done to specification.

This manifests in three distinct needs. First, audit trails: a permanent, timestamped record of site state at every visit, with spatial grounding so that any observation can be traced to a specific location and date. Second, transparency to oversight bodies and legal teams: reports that can be shared externally without interpretation, backed by photographic and geometric evidence. Third, a secondary verification layer that runs independently of the contractor's own reporting — so that discrepancies between what is reported and what is observed can be detected automatically.

### Construction site stakeholders — three distinct roles

**Owners** are making large financial decisions based on information they receive from contractors and consultants, without independent verification. They need transparency before milestone payments, before signing off on structural completions, and before handing a building over to tenants or buyers. Safety and code compliance failures at this stage carry the most severe legal consequences and are the hardest to remediate after the fact. Owners also want to differentiate themselves in the market — a developer who can show investors real-time, evidence-backed progress reports is more credible than one who cannot.

**Consultants** are technically trained but have limited time on site. Their job is to verify that what is being built matches the engineering drawings and building codes. This includes checking whether rebar diameter, spacing, and count match the structural drawings; whether concrete cover is correct; whether safety barriers are in place; whether the sequence of construction matches the plan. Currently this requires a qualified engineer to be physically present when these elements are accessible, which is expensive and often impractical. What they need is a system that flags deviations automatically so they can focus their physical site visits on the highest-risk observations rather than routine checks.

**Contractors** work in the highest-noise, lowest-context environment of all three. They are responsible for coordinating dozens of workers, managing material supply chains, tracking progress against a schedule, and communicating status to both owners and consultants. The biggest source of delay and cost overrun on construction sites is not technical failure — it is communication breakdown. An issue is found, reported up a chain, assigned to someone, and resolved over days or weeks, when in many cases a clear corrective action could have been applied immediately. What contractors need is: a clear picture of where they are against their plan, an early warning when something is off track, a structured description of each issue with a clear next step, and a way to share that information with the right people without friction. The platform should remove the noise from their decision-making, not add to it.

---

## What — Shared Priorities

The following priorities were extracted from the conversation above and reflect pain points shared across all three client types:

**1. Auditing and transparency**
Every site visit should produce a verifiable, timestamped record of what was observed, tied to specific locations. This record should be exportable, shareable, and legally defensible.

**2. Competitive differentiation**
Clients across all verticals want to demonstrate to their own stakeholders that they are adopting modern workflows. The platform should be positioned as something that improves their market credibility, not just their internal operations.

**3. Coverage amplification per worker**
A single field engineer walking a site with a 360° camera should be able to produce the same breadth of verification output that previously required multiple specialists. The goal is to increase the accountability and range of each worker, not to replace workers.

**4. Progress tracking against a work plan**
Raw observations and change reports are not enough. The platform needs to understand what was supposed to happen by when, and compare that against what was actually observed. Milestone tracking, deviation detection, and schedule impact assessment are the outputs — not just descriptions of change.

**5. Quality assurance and compliance**
The platform should be able to make structured compliance observations — not open-ended narratives. Is the rebar correct? Is the safety barrier in place? Did the contractor follow the correct sequence? These observations should be traceable to specific evidence and structured in a way that a non-technical stakeholder can act on.

**6. Communication, coordination, and shared context**
All three parties — owner, consultant, contractor — need to operate from the same factual picture, but they need to see different views of it. An owner wants milestone completion and financial exposure. A consultant wants compliance flags and engineering observations. A contractor wants their issue queue and next steps. The platform should deliver each view without requiring manual re-processing or translation. It should also integrate with the tools these parties already use, so there is no additional friction introduced by adoption.

**7. Issue reporting and resolution time**
Detection of a problem is only the first step. The platform should shorten the time from detection to corrective action to resolution and re-verification. This means generating structured issue tickets, routing them to the right party, providing clear guidance on next steps, and tracking whether and when the issue was resolved.

---

## When — 3-Phase Development Plan

The phases below are structured around client-facing value and build on each other. Technical foundations from prior engineering work (passive 360° SLAM reconstruction, cross-visit spatial registration, VPR-based frame matching, SAM2 mask generation, Gemini VQA, agent chat) are already in place and are the infrastructure that each phase builds on top of.

---

### Phase 1 — Trusted Evidence and Audit Trail

**Theme:** Before anything else, every site visit must produce a verifiable, shareable record that can be trusted by owners, governments, and legal teams.

**Feature: Audit-ready run export**
What it is: At the end of every pipeline run, generate a structured, exportable audit package. This is not a summary report — it is an evidence bundle. It contains every matched station with its before and after image pair, the spatial coordinates of that station in the shared map, the AI-generated change observation for that station, any SAM2 mask overlays, and a timestamp tied to the video capture date. The export format should be both machine-readable (structured JSON) and human-readable (PDF or HTML), and should carry a hash or signature so that tampering is detectable.
Why this first: This is the core deliverable for government clients and for owners who need to make financial decisions. Without this, the platform produces analysis internally but cannot hand anything over to an external party. It is also the foundation that every compliance check and issue ticket in Phase 2 must reference.

**Feature: Spatial map with timestamped coverage**
What it is: A visual representation of the site (the aligned point cloud or a simplified floor plan overlay) showing which areas were covered by each visit and which were not. Each matched station is plotted on this map with its date and change status. Over multiple visits this becomes a timeline — you can select a location on the map and see every observation at that spot across time.
Why this now: Owners and government clients cannot interpret raw before/after pairs without spatial context. Showing them a map of coverage with dates and observations makes the output immediately legible and auditable. It also surfaces coverage gaps — areas the camera walk did not cover — which is itself an audit-relevant observation.

**Feature: Work plan ingestion and milestone coverage mapping**
What it is: Accept a simple structured definition of the work plan — a list of zones, work items, and target completion dates (CSV or JSON, no BIM required to start). Map matched stations to declared work zones automatically based on spatial proximity. For each milestone, report whether the pipeline observed that zone in the latest run, what the change status was, and whether it matches the expected state for that milestone. Output: a milestone coverage report showing confirmed, unconfirmed, and flagged zones.
Why this now: This is the feature that turns the platform from a documentation tool into a progress tracking tool. Owners and consultants can now ask "is zone 4 on track for the concrete pour milestone this week?" and get a spatially grounded answer rather than relying on a contractor's verbal update. It does not require sophisticated BIM integration — a flat zone definition is enough to start.

---

### Phase 2 — Compliance Checking and Issue Generation

**Theme:** Move from documenting what happened to determining whether it is acceptable, and generating a structured action when it is not.

**Feature: Spec-aware compliance observations**
What it is: For structural elements visible in matched pair evidence — rebar cages, columns, slabs, safety barriers — prompt the AI analysis layer with structured, code-aware questions rather than open-ended change descriptions. For example: is the rebar spacing within tolerance? Is the visible concrete cover adequate? Is the safety barrier present and at the correct height? The output is a structured compliance record per observation: element type, location, observed state, expected state per spec, verdict (pass / flag / fail), and the evidence image. This builds on the existing Gemini VQA + SAM2 mask infrastructure and extends it with a spec library — a configurable set of checks and their pass criteria.
Why this: Consultants and government clients need structured compliance output, not narrative descriptions. A consultant cannot submit "the rebar looks roughly correct" as a site inspection record. They need "rebar diameter observed ~16mm, specification requires 16mm, pass" or "lap length appears insufficient at station m-00382, flag for physical inspection." The spec library starts narrow (the most common structural checks) and expands over time.

**Feature: Per-worker field capture protocol and output packaging**
What it is: A defined capture protocol — instructions for how a field engineer should walk a site with a 360° camera to maximise pipeline coverage — paired with an automated output that is generated per walk. The engineer walks the site, uploads the video, and receives a structured output document without any further manual work: coverage map, change summary, compliance observations, and flagged items. This is the coverage amplification feature — one walk by one engineer produces a verification output that previously required multiple specialists.
Why this: The business case for private real estate management companies and contractors is precisely this. If one engineer can do the verification work of three, and the output is trusted by consultants and owners, the cost-quality trade-off changes. This phase makes the pipeline into a deployable field tool rather than a research prototype.

**Feature: Structured issue ticket generation**
What it is: When the compliance layer flags a deviation or the change analysis detects an unexpected observation, automatically generate a structured issue ticket. The ticket contains: a unique ID, the location (spatial coordinates and matched station reference), a description of the problem in plain language, the severity classification, the supporting evidence (before/after images, masks, compliance verdict), and a suggested responsible party. Issue tickets are stored in the run record and are exportable to external project management platforms via webhook or API. Initial integration targets: standard REST webhook output that any PM tool (Jira, Procore, Asana) can consume.
Why this: Detection without a workflow is noise. The issue ticket is the handoff from observation to action. Contractors and consultants need a concrete deliverable they can assign, track, and close — not a report they have to read and manually re-enter into their own systems. Reducing the time between observation and ticket generation is the first half of reducing issue resolution time.

---

### Phase 3 — Communication, Coordination, and Closed-Loop Resolution

**Theme:** Make sure the right observation reaches the right person, with enough context to act immediately, and close the loop when it is resolved.

**Feature: Communication channel integrations**
What it is: Route issue tickets, milestone status updates, and run completion summaries to the communication tools each party already uses. A contractor gets a WhatsApp message with a link to the issue and a one-sentence description. A consultant gets a Slack notification with the compliance flag and a link to the evidence. An owner gets an email with the milestone coverage summary after each run. The message content is role-appropriate — contractors see action-oriented language, consultants see technical observations, owners see financial and schedule implications. The platform does not force anyone to log in to a new tool to get the information they need.
Why this: The biggest adoption barrier for any new platform in construction is friction. If the output of the platform requires people to change their communication habits, they will not use it. By pushing structured notifications into existing channels with a link back to the full evidence, adoption becomes passive — the platform comes to the user.

**Feature: Context tree — structured next-step guidance**
What it is: When an issue ticket is generated, attach a decision-support layer to it. This is the context tree: a structured, conditional path that guides the recipient through "what do I do next." For a rebar deviation, the context tree might say: if the deviation is within 10%, flag for consultant review; if it exceeds 10%, halt work on that element and escalate to the structural engineer; in both cases, re-verify at the next site walk. The context tree is generated by the agent layer (already built in `packages/vpa_ai`) using the issue context, the spec library, and optionally the work plan timeline. It is not a fixed decision tree hardcoded per issue type — it is generated contextually per observation.
Why this: Contractors do not lack work to do — they lack clarity on which work is most urgent and what to do about a specific problem. The context tree reduces the cognitive load of decision-making on site. Instead of having to escalate every deviation to a consultant and wait for a response, the contractor gets a structured guide immediately. This directly reduces issue resolution time.

**Feature: Role-based platform views**
What it is: A multi-party access layer on top of the existing demo UI. Each project has three role types: owner, consultant, contractor. When a user logs in, they see a view of the run data filtered and presented for their role. Owners see: milestone completion percentages, a coverage map with dates, a list of open issues categorised by severity, and financial exposure flags. Consultants see: the full compliance record with pass/fail per element, flagged deviations with evidence, and a list of items requiring physical inspection. Contractors see: their issue queue ranked by priority, the context tree for each open issue, the milestone schedule with coverage status, and a log of what was resolved and re-verified. All three roles share the same underlying spatial evidence — the map, the matched stations, the before/after pairs — but the presentation and emphasis differ.
Why this: Progress tracking and communication only work if the information is packaged correctly for each recipient. A contractor who has to read through a consultant's compliance report to find their action items will not use the platform. Role-based views are what make the platform usable for all three parties simultaneously on the same project.

**Feature: Issue lifecycle tracking and resolution time reporting**
What it is: Extend the issue ticket with a full lifecycle: open → assigned → in progress → resolved → re-verified. Re-verification means the pipeline observed that station in a subsequent run and the deviation is no longer present. Track timestamps at each stage and compute average resolution time per project, per issue type, and per responsible party. Expose this as a project health metric in the owner and consultant views.
Why this: Resolution time is a measurable proxy for how well the platform is working operationally. It is also a commercial proof point: if the platform reduces average issue resolution time from two weeks to four days, that is a concrete number that justifies the cost of the platform to a new client. It also creates accountability — if an issue has been open for three weeks without movement, the platform surfaces that automatically rather than letting it get buried in a chat thread.

---

## Open items

- Define minimum viable work plan schema for Phase 1 milestone ingestion (zones, items, target dates — no BIM required initially).
- Identify first client vertical to pilot against (owner transparency vs consultant compliance vs contractor coordination).
- Decide on Phase 1 audit export format (PDF, structured JSON, or both).
- Scope the Phase 2 spec library — which structural element types, which building codes, what pass/fail criteria for initial release.
- Determine Phase 3 communication integration priority: WhatsApp first (contractor usage patterns) vs Slack (consultant and PM teams).
- Define re-verification logic: what conditions must a subsequent run satisfy to close an issue automatically.
