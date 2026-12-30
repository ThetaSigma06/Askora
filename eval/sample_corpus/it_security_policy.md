# IT Security and Incident Response Policy (SEC-100)

## Password and Authentication Requirements (SEC-201)
Under policy SEC-201, all corporate accounts must use single sign-on (SSO) protected by phishing-resistant multi-factor authentication (MFA) using FIDO2 hardware keys or passkeys. SMS-based one-time passwords are prohibited for administrative and production access. When local passwords are required for legacy systems, they must be at least 16 characters long, stored in the approved enterprise password manager, and rotated immediately upon suspected compromise.

## Data Classification Levels (SEC-215)
Policy SEC-215 defines four data classification tiers: Public, Internal, Confidential, and Restricted. Customer PII, API secrets, signing keys, and unreleased financial statements are classified as Restricted. Restricted data must be encrypted at rest with AES-256 and in transit with TLS 1.3, and may never be pasted into unapproved public AI tools.

## Incident Escalation and Severity SLAs (SEC-301)
Security incidents are triaged by the Security Operations Center (SOC) into four severities under policy SEC-301:
- Severity 1 (SEV-1, Critical): Active data breach, ransomware, or production outage affecting all customers. Initial SOC acknowledgment within 15 minutes; executive briefing within 1 hour; status updates every 30 minutes.
- Severity 2 (SEV-2, High): Confirmed unauthorized access to internal systems or degraded core service. Initial acknowledgment within 30 minutes; status updates every 2 hours.
- Severity 3 (SEV-3, Medium): Isolated malware alert or non-critical vulnerability. Initial acknowledgment within 4 business hours.
- Severity 4 (SEV-4, Low): Policy violation or minor configuration issue. Initial acknowledgment within 2 business days.

The on-call Incident Commander owns coordination for SEV-1 and SEV-2 incidents and can be paged via the PagerDuty channel `#sec-incident-bridge`. Legal and Privacy must be notified within 2 hours of any confirmed SEV-1 incident involving customer personal data to preserve GDPR 72-hour notification readiness.

## Endpoint Security and Device Encryption
All company laptops must run full-disk encryption (FileVault on macOS, BitLocker on Windows), automatic screen lock after 5 minutes of inactivity, and the corporate EDR agent. Personal devices may not store Confidential or Restricted company files locally. Lost or stolen devices must be reported to IT Support within 2 hours so remote wipe can be triggered.

## Access Reviews and Least Privilege (SEC-404)
Production database and cloud IAM permissions follow the principle of least privilege under policy SEC-404. Temporary elevated access uses just-in-time (JIT) approval and expires automatically after 4 hours. Quarterly user access reviews are led by system owners and audited by Compliance within 10 business days of quarter close.

## Software Vulnerability Management
Critical vulnerabilities (CVSS 9.0–10.0) in internet-facing systems must be patched within 48 hours of disclosure. High vulnerabilities (CVSS 7.0–8.9) must be remediated within 7 calendar days, and Medium vulnerabilities (CVSS 4.0–6.9) within 30 calendar days. Exception requests require written CISO approval and expire after 30 days.

## Third-Party Vendor Security Review
Before onboarding any SaaS vendor that processes Internal, Confidential, or Restricted data, Procurement must initiate a vendor security review. Vendors handling Confidential or Restricted data must hold a current SOC 2 Type II report or ISO 27001 certification, renewed annually.
