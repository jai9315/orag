# ORAG 2.0 roadmap

The planned implementation phases are complete; this is not a claim that every
provider, device, browser or production deployment has been validated.

1. Foundation: authenticated, conversation-scoped document workspaces and SPA.
2. Evidence: claim verification, saved verdicts and passage-backed citations.
3. Contradictions: cross-document conflict detection and source inspection.
4. Investigation: bounded asynchronous, multi-section research reports.
5. Retrieval Lab: retrieval stage traces and evidence mapping.
6. Knowledge Graph: grounded extraction, inspection and deletion pruning.
7. Privacy: PRIVATE, HYBRID and CLOUD policy enforcement, consent and dashboard.
8. Evaluation and final integration: synthetic evaluation corpus, measurements,
   workspace UI, security and lifecycle tests and deployment documentation.

Automated tests exercise isolated pipelines, ownership, mocked provider calls and
Node-rendered UI behavior. They do not establish model accuracy or replace live
smoke tests. Still needed on the target setup: Ollama with RTX 3050/WSL2 and CPU
auxiliary models; real Groq and Gemini calls; local Chroma/model downloads and
optional RAGAS; and an interactive browser/accessibility pass. The evaluation
corpus is small and synthetic; collect actual measurements for each deployment.
