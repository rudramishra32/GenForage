# Security review and vulnerability reporting

This is an educational, public, read-only research application, not a financial decision system. Report suspected security issues privately to the repository owner without posting secrets or customer information.

## Audit findings and controls

| Area | Finding before this review | Remediation / result |
|---|---|---|
| Secrets and environment | Exact `.env` was ignored, but common variant names, private key files and some local artifacts were not explicitly excluded from Git and deployment. | Added exclusions to both ignore files, including `.env.*`, `.flaskenv`, local virtual environments and private credential/key patterns. The application requires no API keys, application secret, database credentials, or externally hosted AI service. No credentials are intentionally present. The Vercel project settings list no user-added environment variables; system variables are enabled. Only the variable list/status was checked, not secret values. |
| Secret history | A secret scanner must check history as well as the working tree. | Gitleaks scanned eight commits across both reachable repository branches before this review and found no matches. CI now scans all fetched refs with redacted output. This is evidence, not proof that no secret ever existed; deleted/unreachable history, binary contents and remote service settings are not covered by the matcher. |
| Authentication and roles | No accounts, admin routes, operations that modify stored data, passwords or private API exist. | No authentication/RBAC or password hashing was added to this public research demo; there is nothing privileged for a visitor to access. Future private features must implement proper authentication and server-side authorization before launch. |
| Input protection | Four synthetic presets were already allowlisted and duplicate/unknown arguments rejected. The dynamic routes had no explicit body/query limits or request budget. | Added rejection of request bodies and oversized queries, plus an in-memory fixed-window budget for public dynamic routes (120 requests per client per minute; 2,048 active client windows per process). Limits return HTTP 429 and a Retry-After header, without retaining an IP activity log. Counts are separate between serverless instances; this is not distributed attack protection. |
| XSS and cross-origin | Jinja HTML escaping, a strict script-denying CSP and no CORS grant were already in place. | Retained these controls and tested reflected markup attempts, disallowed routes, traversal and cross-origin response headers. No crossorigin credentials are granted. |
| Configuration | The Flask development entry point explicitly disabled debug, but WSGI construction could inherit a mistaken FLASK_DEBUG setting. | Explicitly disabled Flask debug, testing and propagation/trapping of exceptions during app creation. Existing CSP, anti-framing, permissions, MIME protection and referrer controls are retained. HTTPS/HSTS is handled by Vercel. |
| Database and dependencies | Website has no database, no uploads and no serving-time pickle deserialization. Web runtime needs Flask; separate training requirements are intentional. | Reviewed dependency use and isolated web requirements. Local training modules/dependency manifest are now omitted from the web build without deleting the educational source. CI uses pip-audit and regression tests. Never load a downloaded/untrusted joblib model. |

## Public repository data boundary

The original 500-row workbook remains unchanged in the **public** GitHub repository. It contains identifiers plus financial and demographic fields. The website serves aggregate reports and four invented scenarios only; the workbook is excluded from deployment. Verify the source is synthetic/de-identified and that public redistribution is authorized. Historical duplicate data and local model files remain accessible through Git history. If this is real customer data or redistribution is not authorized, stop public sharing and arrange a separate approved privacy cleanup; this security review does not alter the workbook or rewrite history.

## Verification and limitations

The regression suite covers all public routes, conditional/static assets, 400/404/405/413/414/429/500/503 responses, strict response headers, the synthetic model boundary, resource traversal, unknown and malformed requests, explicit debug disablement, cross-origin policy, bounded abuse controls, and the unchanged model/data pipeline. Run:

```bash
python -m pip install -r requirements-ml.txt
python -m unittest discover -s tests_v2 -v
python -m pip install pip-audit
python -m pip_audit -r requirements.txt
python -m pip_audit -r requirements-ml.txt
```

CI also runs checksum-pinned Gitleaks with redacted output. No guarantee of immunity from hacking or distributed denial of service is implied. Account-level Vercel/GitHub security settings and service-side logs were not audited; do not copy secret values into issue comments or reports.
