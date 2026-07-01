#!/usr/bin/env python3
"""
generate_sim_data.py — Phase 0: Simulated Environment Data Generator
=====================================================================
Loads synthetic_incidents.json, extracts real entities, generates
coherent decoys, and produces sim_data.json for the agentic benchmark.

Usage:
    python generate_sim_data.py [--input PATH] [--output PATH] [--decoy-ratio 2.0] [--seed 42]

Output sim_data.json structure:
    {
      "cmdb": { "configuration_items": [...] },
      "service_catalog": { "business_services": [...], "service_offerings": [...] },
      "knowledge_base": { "articles": [...] },
      "major_incidents": { "records": [...] },
      "problems": { "records": [...] },
      "agent_directory": { "assignment_groups": [...] },
      "category_taxonomy": { ... },
      "priority_matrix": { ... },
      "generation_metadata": { ... }
    }
"""

import json
import argparse
import hashlib
import random
import copy
import os
import re
from collections import defaultdict, Counter
from datetime import datetime, timedelta
from typing import Any

# ============================================================================
# CONFIGURATION
# ============================================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_INPUT = os.path.join(BASE_DIR, "..", "data", "synthetic_incidents.json")
DEFAULT_OUTPUT = os.path.join(BASE_DIR, "..", "data", "sim_data.json")

# Decoy-to-real ratio per entity type (overridable via --decoy-ratio)
DECOY_RATIOS = {
    "ci": 2.0,
    "business_service": 2.0,
    "service_offering": 2.5,
    "kb_article": 1.5,
    "major_incident": 2.0,
    "problem": 2.5,
    "assignment_group": 1.5,
}

# Target counts for synthetic "real" entities when not found in dataset
SYNTHETIC_TARGETS = {
    "ci": 137,
    "kb_article": 577,
    "major_incident": 271,
}

# ============================================================================
# CATEGORY → ENTITY COHERENCE MAPS
# Maps ITSM categories to plausible CI types, KB topics, and MI scenarios
# so synthetic generation stays realistic
# ============================================================================

CATEGORY_CI_MAP = {
    "Network":      [("SW-{loc}-CORE-{seq:02d}", "Network Gear"),
                     ("RTR-{loc}-WAN-{seq:02d}", "Network Gear"),
                     ("FW-{loc}-EDGE-{seq:02d}", "Network Gear"),
                     ("LB-{loc}-APP-{seq:02d}", "Network Gear"),
                     ("AP-{loc}-FL{floor}-{seq:02d}", "Network Gear")],
    "Hardware":     [("SRV-{dc}-PROD-{seq:04d}", "Server"),
                     ("SRV-{dc}-STG-{seq:04d}", "Server"),
                     ("BLADE-{dc}-RACK{floor}-{seq:02d}", "Server"),
                     ("NAS-{dc}-{tier}-{seq:02d}", "Storage"),
                     ("SAN-{dc}-BLOCK-{seq:02d}", "Storage")],
    "Software":     [("APP-{dept}-{app}-{env}", "Application"),
                     ("CLUSTER-{dc}-K8S-{seq:02d}", "Application"),
                     ("QUEUE-{dept}-MQ-{seq:02d}", "Application"),
                     ("WEBSVR-{dc}-{env}-{seq:03d}", "Application")],
    "Database":     [("DB-{dept}-{db_type}-{seq:03d}", "Database Instance"),
                     ("DB-{dc}-REPLICA-{seq:03d}", "Database Instance"),
                     ("CACHE-{dc}-REDIS-{seq:02d}", "Database Instance")],
    "Email":        [("MAIL-{dc}-SMTP-{seq:02d}", "Application"),
                     ("MAIL-{dc}-IMAP-{seq:02d}", "Application"),
                     ("MAILGW-{loc}-{seq:02d}", "Application")],
    "Security":     [("FW-{dc}-IPS-{seq:02d}", "Network Gear"),
                     ("SIEM-{dc}-{seq:02d}", "Application"),
                     ("PAM-{dc}-VAULT-{seq:02d}", "Application"),
                     ("WAF-{dc}-{env}-{seq:02d}", "Network Gear")],
    "Inquiry / Help": [("KIOSK-{loc}-{seq:03d}", "Peripheral"),
                       ("WS-{loc}-{dept}-{seq:05d}", "End User Device"),
                       ("PRINTER-{loc}-FL{floor}-{seq:02d}", "Peripheral")],
    "Request":      [("WS-{loc}-{dept}-{seq:05d}", "End User Device"),
                     ("LAPTOP-{loc}-{seq:05d}", "End User Device"),
                     ("VDIPOOL-{dc}-{dept}-{seq:02d}", "Application")],
}
# Default for categories not explicitly mapped
CATEGORY_CI_DEFAULT = [("SRV-{dc}-{tier}-{seq:04d}", "Server"),
                       ("VM-{dept}-{app}-{seq:03d}", "Server"),
                       ("APP-{dept}-{app}-{env}", "Application")]

CATEGORY_KB_TOPICS = {
    "Network":      ["DNS resolution failure", "VPN tunnel drops", "VLAN misconfiguration",
                     "BGP peering flap", "switch port negotiation", "Wi-Fi auth loop",
                     "MTU mismatch", "DHCP scope exhaustion", "firewall rule conflict",
                     "load balancer health check", "proxy timeout", "packet loss diagnosis"],
    "Hardware":     ["RAID array rebuild", "DIMM ECC errors", "power supply failover",
                     "disk predictive failure", "BIOS firmware update", "iLO/iDRAC access",
                     "fan speed alert", "chassis intrusion", "NIC teaming failure",
                     "hot-swap procedure", "hardware compatibility check"],
    "Software":     ["application crash dump analysis", "dependency conflict resolution",
                     "service restart procedure", "patch rollback steps", "log rotation config",
                     "memory leak diagnosis", "thread pool exhaustion", "config drift detection",
                     "silent installation switches", "license activation failure"],
    "Database":     ["query plan regression", "deadlock troubleshooting", "replication lag",
                     "tablespace expansion", "index rebuild procedure", "backup verification",
                     "connection pool saturation", "slow query optimization", "failover runbook"],
    "Email":        ["mail queue flush", "SPF/DKIM/DMARC setup", "mailbox migration",
                     "attachment size limit", "distribution list sync", "autodiscover failure",
                     "quarantine release", "transport rule configuration", "journal archival"],
    "Security":     ["account lockout investigation", "MFA enrollment", "certificate renewal",
                     "privilege escalation review", "malware quarantine steps",
                     "SIEM alert tuning", "vulnerability scan remediation",
                     "firewall change request", "data loss prevention policy"],
    "Inquiry / Help": ["password reset self-service", "new hire onboarding checklist",
                       "VPN client installation", "printer driver setup", "software request form",
                       "shared drive access", "mobile device enrollment"],
    "Request":      ["new laptop provisioning", "software license request", "access badge request",
                     "VDI desktop setup", "conference room equipment", "monitor calibration"],
}
CATEGORY_KB_DEFAULT = ["general troubleshooting steps", "escalation procedure",
                       "SLA breach response", "change management process",
                       "incident communication template", "service restoration checklist"]

CATEGORY_MI_SCENARIOS = {
    "Network":      ["Core switch failure causing site-wide outage",
                     "WAN link saturation impacting remote offices",
                     "DNS infrastructure failure — name resolution down",
                     "Firewall rule push error blocking production traffic"],
    "Hardware":     ["Storage array controller failure — data unavailable",
                     "Datacenter cooling failure — emergency server shutdown",
                     "SAN fabric split-brain — multiple LUN conflicts",
                     "Compute cluster node cascade failure"],
    "Software":     ["Critical application unresponsive after patch deployment",
                     "Middleware queue broker crash — transaction backlog",
                     "Container orchestration failure — pods in CrashLoopBackOff",
                     "SSO provider outage — all web apps inaccessible"],
    "Database":     ["Primary database failover with data replication lag",
                     "Mass table corruption after storage firmware bug",
                     "Connection pool exhaustion — application-wide DB timeouts"],
    "Email":        ["Exchange transport service down — no mail flow org-wide",
                     "Email gateway spam filter false-positive blocking all inbound",
                     "Mailbox database dismounted — users cannot access mail"],
    "Security":     ["Ransomware detected on file server — containment initiated",
                     "Active Directory replication failure — auth service degraded",
                     "DDoS attack saturating edge firewalls",
                     "Compromised service account — lateral movement detected"],
}
CATEGORY_MI_DEFAULT = ["Service degradation impacting multiple business units",
                       "Infrastructure failure with cascading downstream impact",
                       "Unplanned outage requiring emergency change advisory board"]

# ============================================================================
# FIELD MAPPING — handles common naming variants in ServiceNow data
# ============================================================================

# Each key maps to a list of possible field names (checked in order)
FIELD_ALIASES = {
    "number":            ["number", "incident_number", "sys_id", "id"],
    "short_description": ["short_description", "title", "summary"],
    "description":       ["description", "detailed_description", "long_description"],
    "category":          ["category", "incident_category"],
    "subcategory":       ["subcategory", "sub_category", "incident_subcategory"],
    "priority":          ["priority", "incident_priority"],
    "urgency":           ["urgency"],
    "impact":            ["impact"],
    "assignment_group":  ["assignment_group", "assigned_group", "group"],
    "assigned_to":       ["assigned_to", "assignee"],
    "business_service":  ["business_service", "service", "cmdb_ci_service"],
    "cmdb_ci":           ["cmdb_ci", "configuration_item", "ci", "ci_name"],
    "state":             ["state", "incident_state", "status"],
    "caller":            ["caller_id", "caller", "opened_by", "reporter"],
    "opened_at":         ["opened_at", "created_at", "sys_created_on"],
    "resolved_at":       ["resolved_at", "closed_at"],
    "close_notes":       ["close_notes", "resolution_notes", "resolution"],
}

# Fields that may hold reference lists (KB, MI, Problem)
REF_FIELD_ALIASES = {
    "kb_references":     ["kb_references", "kb_articles", "knowledge_articles",
                          "kb_refs", "knowledge_base_refs", "related_kb"],
    "mi_references":     ["mi_references", "major_incident_refs",
                          "major_incidents", "mi_refs", "related_mi"],
    "problem_references": ["problem_references", "problem_refs", "problems",
                           "related_problems", "problem_ids"],
}


def resolve_field(record: dict, field_key: str, aliases: dict = None) -> Any:
    """Try each alias for a field key and return the first match found."""
    aliases = aliases or FIELD_ALIASES
    for alias in aliases.get(field_key, [field_key]):
        if alias in record:
            return record[alias]
    return None


def resolve_field_name(record: dict, field_key: str, aliases: dict = None) -> str:
    """Return the actual field name used in the record for a logical key."""
    aliases = aliases or FIELD_ALIASES
    for alias in aliases.get(field_key, [field_key]):
        if alias in record:
            return alias
    return field_key


# ============================================================================
# DATA LOADING & EXTRACTION
# ============================================================================

def load_incidents(path: str) -> list[dict]:
    """Load incidents from the synthetic dataset file."""
    with open(path, "r") as f:
        data = json.load(f)

    records = data.get("records", data.get("incidents", []))
    if not records:
        # Maybe it's a flat list
        if isinstance(data, list):
            records = data

    incidents = []
    for rec in records:
        inc = rec.get("incident_data", rec)
        # Carry metadata alongside if present
        meta = rec.get("metadata", {})
        inc["_metadata"] = meta
        incidents.append(inc)

    print(f"[INFO] Loaded {len(incidents)} incidents from {path}")
    return incidents


def extract_entities(incidents: list[dict]) -> dict:
    """
    Walk all incidents and extract unique entities + their co-occurrence context.
    Returns dict of sets/dicts keyed by entity type.
    """
    ent = {
        "categories": defaultdict(set),        # category -> set of subcategories
        "priorities": set(),
        "assignment_groups": set(),
        "business_services": set(),
        "cis": set(),
        "kb_refs": set(),
        "mi_refs": set(),
        "problem_refs": set(),
        # Co-occurrence maps (for coherent decoy generation)
        "ci_to_service": defaultdict(set),
        "ci_to_category": defaultdict(set),
        "group_to_category": defaultdict(set),
        "service_to_category": defaultdict(set),
        "category_to_priority": defaultdict(Counter),
        "kb_to_category": defaultdict(set),
        "mi_to_category": defaultdict(set),
        "problem_to_category": defaultdict(set),
        # Full incident refs for building rich records
        "ci_incidents": defaultdict(list),
        "service_incidents": defaultdict(list),
        "group_incidents": defaultdict(list),
    }

    for inc in incidents:
        cat = resolve_field(inc, "category") or "Unknown"
        subcat = resolve_field(inc, "subcategory") or "General"
        pri = resolve_field(inc, "priority")
        group = resolve_field(inc, "assignment_group")
        svc = resolve_field(inc, "business_service")
        ci = resolve_field(inc, "cmdb_ci")

        ent["categories"][cat].add(subcat)
        if pri:
            ent["priorities"].add(str(pri))
            ent["category_to_priority"][cat][str(pri)] += 1
        if group:
            ent["assignment_groups"].add(group)
            ent["group_to_category"][group].add(cat)
            ent["group_incidents"][group].append(inc)
        if svc:
            ent["business_services"].add(svc)
            ent["service_to_category"][svc].add(cat)
            ent["service_incidents"][svc].append(inc)
        if ci:
            ent["cis"].add(ci)
            ent["ci_to_service"][ci].add(svc or "Unassigned")
            ent["ci_to_category"][ci].add(cat)
            ent["ci_incidents"][ci].append(inc)

        # Reference lists
        meta = inc.get("_metadata", {})
        combined = {**inc, **meta}

        for kb in _extract_refs(combined, "kb_references"):
            ent["kb_refs"].add(kb)
            ent["kb_to_category"][kb].add(cat)
        for mi in _extract_refs(combined, "mi_references"):
            ent["mi_refs"].add(mi)
            ent["mi_to_category"][mi].add(cat)
        for prob in _extract_refs(combined, "problem_references"):
            ent["problem_refs"].add(prob)
            ent["problem_to_category"][prob].add(cat)

    _print_extraction_summary(ent)
    return ent


def _extract_refs(record: dict, ref_key: str) -> list[str]:
    """Pull reference IDs from a record, handling strings, lists, dicts."""
    val = resolve_field(record, ref_key, REF_FIELD_ALIASES)
    if val is None:
        return []
    if isinstance(val, str):
        # Could be comma-separated or JSON-encoded
        if val.startswith("["):
            try:
                val = json.loads(val)
            except json.JSONDecodeError:
                return [v.strip() for v in val.split(",") if v.strip()]
        else:
            return [v.strip() for v in val.split(",") if v.strip()]
    if isinstance(val, list):
        refs = []
        for item in val:
            if isinstance(item, dict):
                refs.append(item.get("id") or item.get("number") or
                            item.get("sys_id") or item.get("ref") or
                            str(item))
            else:
                refs.append(str(item))
        return refs
    return [str(val)]


def _print_extraction_summary(ent: dict):
    print("\n" + "=" * 60)
    print("EXTRACTION SUMMARY")
    print("=" * 60)
    print(f"  Categories:        {len(ent['categories'])}")
    print(f"  Subcategories:     {sum(len(v) for v in ent['categories'].values())}")
    print(f"  Priorities:        {sorted(ent['priorities'])}")
    print(f"  Assignment Groups: {len(ent['assignment_groups'])}")
    print(f"  Business Services: {len(ent['business_services'])}")
    print(f"  Config Items (CI): {len(ent['cis'])}")
    print(f"  KB References:     {len(ent['kb_refs'])}")
    print(f"  MI References:     {len(ent['mi_refs'])}")
    print(f"  Problem References:{len(ent['problem_refs'])}")
    print("=" * 60 + "\n")


# ============================================================================
# DECOY GENERATION POOLS
# ============================================================================

# Realistic ITSM decoy templates — these mix with extracted data to produce
# plausible-but-wrong distractors that test agent discrimination ability.

DECOY_CI_TEMPLATES = [
    # Servers
    "SRV-{loc}-{tier}-{seq:04d}", "VM-{dept}-{app}-{seq:03d}",
    "HOST-{dc}-PROD-{seq:04d}", "SRV-{dc}-STG-{seq:04d}",
    # Network
    "SW-{loc}-CORE-{seq:02d}", "FW-{loc}-EDGE-{seq:02d}",
    "RTR-{dc}-WAN-{seq:02d}", "LB-{dc}-APP-{seq:02d}",
    # Storage
    "NAS-{dc}-{tier}-{seq:02d}", "SAN-{dc}-BLOCK-{seq:02d}",
    # Applications
    "APP-{dept}-{app}-{env}", "DB-{dept}-{db_type}-{seq:03d}",
    "CLUSTER-{dc}-K8S-{seq:02d}", "QUEUE-{dept}-MQ-{seq:02d}",
    # Endpoints
    "WS-{loc}-{dept}-{seq:05d}", "LAPTOP-{loc}-{seq:05d}",
    "PRINTER-{loc}-FL{floor}-{seq:02d}", "KIOSK-{loc}-{seq:03d}",
]

DECOY_SERVICE_NAMES = [
    "Enterprise {app} Platform", "{dept} Workflow Automation",
    "Global {app} Service", "{dept} Data Analytics Suite",
    "Cloud {app} Infrastructure", "Managed {app} Operations",
    "{dept} Collaboration Hub", "Digital {app} Gateway",
    "Core {app} Engine", "{dept} Identity Services",
    "{dept} Monitoring & Observability", "Unified {app} Messaging",
    "Smart {app} Orchestration", "{dept} DevOps Pipeline",
    "Secure {app} Access", "{dept} Integration Fabric",
]

DECOY_KB_TITLE_TEMPLATES = [
    "KB{seq:07d}: How to resolve {issue} in {system}",
    "KB{seq:07d}: Troubleshooting {symptom} for {system}",
    "KB{seq:07d}: {system} — {action} procedure",
    "KB{seq:07d}: Known issue — {symptom} after {event}",
    "KB{seq:07d}: SOP for {action} on {system}",
    "KB{seq:07d}: FAQ — {issue} in {system} environment",
    "KB{seq:07d}: Workaround for {symptom} in {system} v{ver}",
    "KB{seq:07d}: Step-by-step {action} guide for {system}",
]

DECOY_GROUP_TEMPLATES = [
    "{dept} — L{level} Support", "{dept} — {specialty} Team",
    "{region} {dept} Operations", "Global {dept} Engineering",
    "{dept} — Incident Response", "{dept} — Change Management",
    "{dept} — Platform Admin", "{region} {dept} Service Desk",
    "{dept} — SRE Team", "{dept} — Security Operations",
]

# Fill-in pools for templates
FILL_POOLS = {
    "loc":       ["NYC", "SFO", "LDN", "TYO", "SYD", "BLR", "FRA", "SEA",
                  "CHI", "DFW", "SIN", "HKG", "DUB", "AMS", "MUM"],
    "dc":        ["DC1", "DC2", "DC3", "AZ1", "AZ2", "AZ3", "GCP1", "AWS1"],
    "tier":      ["WEB", "APP", "DB", "CACHE", "BATCH", "API", "ETL"],
    "dept":      ["Finance", "HR", "Engineering", "Sales", "Marketing",
                  "Legal", "Procurement", "Security", "Compliance",
                  "Customer Success", "Product", "IT Operations",
                  "Data Science", "Infrastructure", "Platform"],
    "app":       ["SAP", "Salesforce", "Workday", "ServiceNow", "Jira",
                  "Confluence", "Slack", "Teams", "Zoom", "Oracle",
                  "Dynamics", "NetSuite", "Tableau", "Splunk", "PagerDuty",
                  "Jenkins", "GitLab", "Artifactory", "Vault", "Terraform"],
    "env":       ["PROD", "STG", "DEV", "QA", "UAT", "PERF", "DR"],
    "db_type":   ["PSQL", "MYSQL", "MSSQL", "MONGO", "REDIS", "ORACLE", "CASS"],
    "region":    ["AMER", "EMEA", "APAC", "LATAM", "Global"],
    "specialty": ["Network", "Database", "Storage", "Cloud", "Desktop",
                  "Application", "Middleware", "Identity", "Endpoint", "VDI"],
    "level":     ["1", "2", "3"],
    "floor":     ["1", "2", "3", "4", "5", "6", "7", "8"],
    "issue":     ["login failures", "slow performance", "sync errors",
                  "timeout errors", "permission denied", "certificate expiry",
                  "disk space alerts", "memory leaks", "connection drops",
                  "replication lag", "backup failures", "queue buildup"],
    "symptom":   ["high CPU utilization", "intermittent connectivity",
                  "authentication errors", "data mismatch", "slow queries",
                  "service unavailable (503)", "connection refused",
                  "TLS handshake failure", "DNS resolution timeout",
                  "out-of-memory crashes", "job scheduler stalls"],
    "system":    ["Active Directory", "Exchange Online", "VMware vSphere",
                  "Kubernetes", "AWS EC2", "Azure AD", "Oracle EBS",
                  "SAP HANA", "Cisco ISE", "F5 BIG-IP", "Palo Alto NGFW",
                  "Citrix Virtual Apps", "NetBackup", "Commvault"],
    "action":    ["failover", "patching", "restart", "migration",
                  "certificate renewal", "password reset", "escalation",
                  "rollback", "capacity expansion", "firmware update"],
    "event":     ["patch Tuesday update", "datacenter migration",
                  "certificate rotation", "DR failover test",
                  "OS upgrade", "firewall rule change",
                  "load balancer reconfiguration", "DNS cutover"],
    "ver":       ["3.2", "4.0", "5.1", "6.3", "7.0", "8.2", "9.1",
                  "10.0", "11.5", "2024.1", "2024.3", "2025.1"],
}

MI_IMPACT_TEMPLATES = [
    "Widespread {system} outage affecting {region} users",
    "Critical {symptom} across {service} infrastructure",
    "Complete loss of {service} for {dept} department",
    "{system} failure causing cascading impact on {service}",
    "Security incident: unauthorized {action} detected on {system}",
    "Data integrity issue in {system} — {region} scope",
    "Performance degradation: {symptom} impacting SLA compliance",
]

PROBLEM_TITLE_TEMPLATES = [
    "PRB: Recurring {symptom} in {system}",
    "PRB: Root cause analysis — {issue} on {system}",
    "PRB: Chronic {symptom} traced to {system} misconfiguration",
    "PRB: Design flaw in {system} causing {issue}",
    "PRB: Vendor defect — {system} {symptom}",
    "PRB: Capacity planning failure — {system} {issue}",
]


# ============================================================================
# DECOY GENERATORS
# ============================================================================

class DecoyGenerator:
    """Generates coherent, realistic ITSM decoy records."""

    def __init__(self, entities: dict, rng: random.Random, decoy_ratio: float = 2.0):
        self.ent = entities
        self.rng = rng
        self.base_ratio = decoy_ratio
        self._seq_counters = defaultdict(int)
        # Pre-extract category list for assignment
        self.categories = list(entities["categories"].keys())

    def _seq(self, ns: str) -> int:
        self._seq_counters[ns] += 1
        return self._seq_counters[ns]

    def _fill(self, template: str, extra: dict = None) -> str:
        """Fill a template string with random pool values."""
        fills = {}
        for key, pool in FILL_POOLS.items():
            fills[key] = self.rng.choice(pool)
        fills["seq"] = self.rng.randint(1, 9999)
        if extra:
            fills.update(extra)
        try:
            return template.format(**fills)
        except (KeyError, IndexError):
            return template

    def _make_sys_id(self, prefix: str, idx: int) -> str:
        raw = f"{prefix}-{idx}-{self.rng.randint(0, 99999)}"
        return hashlib.md5(raw.encode()).hexdigest()[:32]

    def _random_date(self, start_days_ago: int = 730, end_days_ago: int = 1) -> str:
        days = self.rng.randint(end_days_ago, start_days_ago)
        dt = datetime.now() - timedelta(days=days)
        dt = dt.replace(
            hour=self.rng.randint(0, 23),
            minute=self.rng.randint(0, 59),
            second=self.rng.randint(0, 59)
        )
        return dt.strftime("%Y-%m-%d %H:%M:%S")

    def _n_decoys(self, entity_type: str, real_count: int) -> int:
        ratio = DECOY_RATIOS.get(entity_type, self.base_ratio)
        return max(3, int(real_count * ratio))

    # ------------------------------------------------------------------
    # Configuration Items
    # ------------------------------------------------------------------
    def generate_ci_records(self) -> tuple[list[dict], list[dict]]:
        """Build real CI records + decoy CIs. Returns (real, decoys).
        If no CIs found in data, synthesizes them from categories & services."""
        real_cis = []

        if self.ent["cis"]:
            # --- Extracted from dataset ---
            for ci_name in sorted(self.ent["cis"]):
                services = list(self.ent["ci_to_service"].get(ci_name, {"Unassigned"}))
                categories = list(self.ent["ci_to_category"].get(ci_name, set()))
                inc_count = len(self.ent["ci_incidents"].get(ci_name, []))
                ci_class = self._infer_ci_class(ci_name)

                real_cis.append({
                    "sys_id": self._make_sys_id("ci-real", len(real_cis)),
                    "name": ci_name,
                    "ci_class": ci_class,
                    "operational_status": self.rng.choice(
                        ["Operational", "Operational", "Operational", "Degraded", "Maintenance"]),
                    "environment": self._infer_environment(ci_name),
                    "business_services": services,
                    "related_categories": categories,
                    "incident_count_12m": inc_count,
                    "install_date": self._random_date(1095, 180),
                    "last_discovered": self._random_date(30, 0),
                    "is_real": True,
                })
        else:
            # --- Synthesize from categories & services ---
            target = SYNTHETIC_TARGETS.get("ci", 137)
            print(f"[SYNTH] No CIs in dataset — generating {target} synthetic CIs")
            real_cis = self._synthesize_cis(target)

        n_decoys = self._n_decoys("ci", len(real_cis))
        decoy_cis = []
        used_names = {ci["name"] for ci in real_cis}
        for i in range(n_decoys):
            tmpl = self.rng.choice(DECOY_CI_TEMPLATES)
            name = self._fill(tmpl)
            while name in used_names:
                name = self._fill(tmpl)
            used_names.add(name)

            # Assign to a random (wrong-ish) service & category for distraction
            fake_svc = self.rng.choice(
                list(self.ent["business_services"]) or ["General IT"])
            fake_cat = self.rng.choice(self.categories) if self.categories else "Other"

            decoy_cis.append({
                "sys_id": self._make_sys_id("ci-decoy", i),
                "name": name,
                "ci_class": self._infer_ci_class(name),
                "operational_status": self.rng.choice(
                    ["Operational", "Operational", "Retired", "Degraded"]),
                "environment": self._infer_environment(name),
                "business_services": [fake_svc],
                "related_categories": [fake_cat],
                "incident_count_12m": self.rng.randint(0, 5),
                "install_date": self._random_date(1095, 180),
                "last_discovered": self._random_date(60, 0),
                "is_real": False,
            })

        return real_cis, decoy_cis

    def _synthesize_cis(self, target: int) -> list[dict]:
        """Generate synthetic CIs distributed across categories & services."""
        cis = []
        used_names = set()
        services = sorted(self.ent["business_services"]) or ["General IT"]

        # Distribute CIs proportionally across categories
        cats = self.categories if self.categories else ["Other"]
        per_cat = max(1, target // len(cats))
        remainder = target - per_cat * len(cats)

        for cat in cats:
            count = per_cat + (1 if remainder > 0 else 0)
            remainder -= 1
            templates = CATEGORY_CI_MAP.get(cat, CATEGORY_CI_DEFAULT)

            # Pick services related to this category
            related_svcs = [s for s, sc in self.ent["service_to_category"].items()
                            if cat in sc]
            if not related_svcs:
                related_svcs = services

            for _ in range(count):
                tmpl, ci_class = self.rng.choice(templates)
                name = self._fill(tmpl)
                attempts = 0
                while name in used_names and attempts < 20:
                    name = self._fill(tmpl)
                    attempts += 1
                if name in used_names:
                    # Force uniqueness with suffix
                    name = f"{name}-{self._seq('ci_dedup')}"
                used_names.add(name)

                svc = self.rng.choice(related_svcs)
                cis.append({
                    "sys_id": self._make_sys_id("ci-synth", len(cis)),
                    "name": name,
                    "ci_class": ci_class,
                    "operational_status": self.rng.choice(
                        ["Operational"] * 7 + ["Degraded", "Maintenance"]),
                    "environment": self._infer_environment(name),
                    "business_services": [svc],
                    "related_categories": [cat],
                    "incident_count_12m": self.rng.randint(1, 30),
                    "install_date": self._random_date(1095, 180),
                    "last_discovered": self._random_date(30, 0),
                    "is_real": True,
                })

        return cis

    def _infer_ci_class(self, name: str) -> str:
        n = name.upper()
        if any(k in n for k in ["SRV", "HOST", "VM", "ESX"]):
            return "Server"
        if any(k in n for k in ["SW-", "RTR", "FW-", "LB-"]):
            return "Network Gear"
        if any(k in n for k in ["NAS", "SAN"]):
            return "Storage"
        if any(k in n for k in ["APP-", "CLUSTER", "QUEUE"]):
            return "Application"
        if any(k in n for k in ["DB-"]):
            return "Database Instance"
        if any(k in n for k in ["WS-", "LAPTOP", "DESKTOP"]):
            return "End User Device"
        if any(k in n for k in ["PRINTER", "KIOSK"]):
            return "Peripheral"
        return "Other"

    def _infer_environment(self, name: str) -> str:
        n = name.upper()
        for env in ["PROD", "STG", "DEV", "QA", "UAT", "PERF", "DR"]:
            if env in n:
                return env
        return self.rng.choice(["PROD", "PROD", "STG", "DEV"])

    # ------------------------------------------------------------------
    # Business Services & Service Offerings
    # ------------------------------------------------------------------
    def generate_service_records(self) -> tuple[list[dict], list[dict], list[dict]]:
        """Returns (real_services, decoy_services, service_offerings)."""
        real_svcs = []
        for svc_name in sorted(self.ent["business_services"]):
            categories = list(self.ent["service_to_category"].get(svc_name, set()))
            inc_count = len(self.ent["service_incidents"].get(svc_name, []))
            sla_pct = round(self.rng.uniform(95.0, 99.99), 2)

            real_svcs.append({
                "sys_id": self._make_sys_id("svc-real", len(real_svcs)),
                "name": svc_name,
                "service_status": "Live",
                "service_classification": self.rng.choice(
                    ["Business Service", "Technical Service"]),
                "owned_by_group": self.rng.choice(
                    list(self.ent["assignment_groups"]) or ["IT Operations"]),
                "related_categories": categories,
                "incident_count_12m": inc_count,
                "sla_compliance_pct": sla_pct,
                "criticality": self._assign_criticality(inc_count),
                "is_real": True,
            })

        n_decoys = self._n_decoys("business_service", len(real_svcs))
        decoy_svcs = []
        used_names = set(self.ent["business_services"])
        for i in range(n_decoys):
            tmpl = self.rng.choice(DECOY_SERVICE_NAMES)
            name = self._fill(tmpl, {"service": self.rng.choice(
                list(FILL_POOLS["app"]))})
            while name in used_names:
                name = self._fill(tmpl, {"service": self.rng.choice(
                    list(FILL_POOLS["app"]))})
            used_names.add(name)

            decoy_svcs.append({
                "sys_id": self._make_sys_id("svc-decoy", i),
                "name": name,
                "service_status": self.rng.choice(["Live", "Live", "Pipeline", "Retired"]),
                "service_classification": self.rng.choice(
                    ["Business Service", "Technical Service"]),
                "owned_by_group": self.rng.choice(
                    list(self.ent["assignment_groups"]) or ["IT Operations"]),
                "related_categories": [self.rng.choice(
                    self.categories or ["Other"])],
                "incident_count_12m": self.rng.randint(0, 8),
                "sla_compliance_pct": round(self.rng.uniform(90.0, 99.99), 2),
                "criticality": self.rng.choice(["1 - Critical", "2 - High",
                                                "3 - Medium", "4 - Low"]),
                "is_real": False,
            })

        # Service offerings (2-4 per real service, 1-2 per decoy)
        offerings = []
        for svc in real_svcs:
            offerings.extend(self._make_offerings(svc, is_real=True))
        for svc in decoy_svcs:
            offerings.extend(self._make_offerings(svc, is_real=False))

        return real_svcs, decoy_svcs, offerings

    def _make_offerings(self, svc: dict, is_real: bool) -> list[dict]:
        count = self.rng.randint(2, 4) if is_real else self.rng.randint(1, 2)
        offering_types = ["Standard", "Premium", "Emergency", "Self-Service",
                          "Automated", "Managed", "Basic"]
        chosen = self.rng.sample(offering_types, min(count, len(offering_types)))
        results = []
        for otype in chosen:
            results.append({
                "sys_id": self._make_sys_id("off", self._seq("offering")),
                "name": f"{svc['name']} — {otype}",
                "parent_service": svc["name"],
                "parent_service_id": svc["sys_id"],
                "type": otype,
                "availability": self.rng.choice(
                    ["24x7", "Business Hours", "Extended Hours"]),
                "sla_target_hours": self.rng.choice([1, 2, 4, 8, 24, 48]),
                "is_real": is_real,
            })
        return results

    def _assign_criticality(self, inc_count: int) -> str:
        if inc_count > 20:
            return "1 - Critical"
        if inc_count > 10:
            return "2 - High"
        if inc_count > 3:
            return "3 - Medium"
        return "4 - Low"

    # ------------------------------------------------------------------
    # Knowledge Base Articles
    # ------------------------------------------------------------------
    def generate_kb_records(self) -> tuple[list[dict], list[dict]]:
        """Build real KB records + decoy KBs.
        If no KBs found in data, synthesizes them from categories."""
        real_kbs = []

        if self.ent["kb_refs"]:
            # --- Extracted from dataset ---
            for kb_ref in sorted(self.ent["kb_refs"]):
                categories = list(self.ent["kb_to_category"].get(kb_ref, set()))
                kb_number = kb_ref if re.match(r"KB\d+", str(kb_ref), re.I) else \
                    f"KB{self._seq('kb_real'):07d}"

                real_kbs.append({
                    "sys_id": self._make_sys_id("kb-real", len(real_kbs)),
                    "number": kb_number,
                    "original_ref": kb_ref,
                    "title": self._generate_kb_title(categories, is_real=True),
                    "categories": categories,
                    "workflow_state": "Published",
                    "useful_count": self.rng.randint(5, 200),
                    "view_count": self.rng.randint(50, 5000),
                    "created_on": self._random_date(730, 30),
                    "updated_on": self._random_date(90, 0),
                    "is_real": True,
                })
        else:
            # --- Synthesize from categories & subcategories ---
            target = SYNTHETIC_TARGETS.get("kb_article", 577)
            print(f"[SYNTH] No KB refs in dataset — generating {target} synthetic KB articles")
            real_kbs = self._synthesize_kbs(target)

        n_decoys = self._n_decoys("kb_article", len(real_kbs))
        decoy_kbs = []
        for i in range(n_decoys):
            fake_cats = [self.rng.choice(self.categories or ["Other"])]
            decoy_kbs.append({
                "sys_id": self._make_sys_id("kb-decoy", i),
                "number": f"KB{9000000 + i:07d}",
                "original_ref": None,
                "title": self._generate_kb_title(fake_cats, is_real=False),
                "categories": fake_cats,
                "workflow_state": self.rng.choice(
                    ["Published", "Published", "Draft", "Retired"]),
                "useful_count": self.rng.randint(0, 50),
                "view_count": self.rng.randint(10, 1000),
                "created_on": self._random_date(730, 30),
                "updated_on": self._random_date(180, 0),
                "is_real": False,
            })

        return real_kbs, decoy_kbs

    def _synthesize_kbs(self, target: int) -> list[dict]:
        """Generate synthetic KB articles distributed across categories."""
        kbs = []
        cats = self.categories if self.categories else ["Other"]
        subcats_map = self.ent["categories"]  # cat -> set of subcategories
        per_cat = max(1, target // len(cats))
        remainder = target - per_cat * len(cats)

        kb_seq = 1000000  # Starting KB number range

        for cat in cats:
            count = per_cat + (1 if remainder > 0 else 0)
            remainder -= 1
            topics = CATEGORY_KB_TOPICS.get(cat, CATEGORY_KB_DEFAULT)
            subcats = sorted(subcats_map.get(cat, {"General"}))

            for j in range(count):
                topic = self.rng.choice(topics)
                subcat = self.rng.choice(subcats)
                kb_num = f"KB{kb_seq + len(kbs):07d}"

                # Vary title patterns for realism
                title_patterns = [
                    f"{kb_num}: How to resolve {topic}",
                    f"{kb_num}: Troubleshooting {topic}",
                    f"{kb_num}: {topic} — resolution steps",
                    f"{kb_num}: Known issue — {topic}",
                    f"{kb_num}: SOP for {topic}",
                    f"{kb_num}: FAQ — {topic}",
                    f"{kb_num}: Workaround for {topic}",
                    f"{kb_num}: {subcat} — {topic} guide",
                ]
                title = self.rng.choice(title_patterns)

                # Related groups for this category
                related_groups = [g for g, gc in
                                  self.ent["group_to_category"].items() if cat in gc]

                kbs.append({
                    "sys_id": self._make_sys_id("kb-synth", len(kbs)),
                    "number": kb_num,
                    "original_ref": None,
                    "title": title,
                    "categories": [cat],
                    "subcategory": subcat,
                    "applicable_groups": related_groups[:3] if related_groups else [],
                    "workflow_state": "Published",
                    "useful_count": self.rng.randint(5, 300),
                    "view_count": self.rng.randint(50, 8000),
                    "created_on": self._random_date(730, 30),
                    "updated_on": self._random_date(90, 0),
                    "is_real": True,
                })

        return kbs

    def _generate_kb_title(self, categories: list, is_real: bool) -> str:
        tmpl = self.rng.choice(DECOY_KB_TITLE_TEMPLATES)
        return self._fill(tmpl, {"seq": self._seq("kb_title")})

    # ------------------------------------------------------------------
    # Major Incidents
    # ------------------------------------------------------------------
    def generate_mi_records(self) -> tuple[list[dict], list[dict]]:
        """Build real MI records + decoy MIs.
        If no MIs found in data, synthesizes them from categories & services."""
        real_mis = []

        if self.ent["mi_refs"]:
            # --- Extracted from dataset ---
            for mi_ref in sorted(self.ent["mi_refs"]):
                categories = list(self.ent["mi_to_category"].get(mi_ref, set()))
                mi_number = mi_ref if re.match(r"MI\d+", str(mi_ref), re.I) else \
                    f"MI{self._seq('mi_real'):06d}"

                real_mis.append({
                    "sys_id": self._make_sys_id("mi-real", len(real_mis)),
                    "number": mi_number,
                    "original_ref": mi_ref,
                    "short_description": self._fill(
                        self.rng.choice(MI_IMPACT_TEMPLATES),
                        {"service": self.rng.choice(
                            list(self.ent["business_services"]) or ["Core IT"])}),
                    "state": self.rng.choice(["Resolved", "Resolved", "Closed",
                                              "Under Investigation"]),
                    "priority": self.rng.choice(["1 - Critical", "2 - High"]),
                    "related_categories": categories,
                    "affected_services": self._pick_services(categories, 1, 3),
                    "opened_at": self._random_date(365, 7),
                    "resolved_at": self._random_date(6, 0),
                    "child_incident_count": self.rng.randint(3, 50),
                    "is_real": True,
                })
        else:
            # --- Synthesize from categories & services ---
            target = SYNTHETIC_TARGETS.get("major_incident", 271)
            print(f"[SYNTH] No MI refs in dataset — generating {target} synthetic MIs")
            real_mis = self._synthesize_mis(target)

        n_decoys = self._n_decoys("major_incident", len(real_mis))
        decoy_mis = []
        for i in range(n_decoys):
            fake_cats = [self.rng.choice(self.categories or ["Other"])]
            decoy_mis.append({
                "sys_id": self._make_sys_id("mi-decoy", i),
                "number": f"MI{800000 + i:06d}",
                "original_ref": None,
                "short_description": self._fill(
                    self.rng.choice(MI_IMPACT_TEMPLATES),
                    {"service": self.rng.choice(
                        list(self.ent["business_services"]) or ["Core IT"])}),
                "state": self.rng.choice(["Resolved", "Closed", "Cancelled"]),
                "priority": self.rng.choice(["1 - Critical", "2 - High", "3 - Medium"]),
                "related_categories": fake_cats,
                "affected_services": [self.rng.choice(
                    list(self.ent["business_services"]) or ["N/A"])],
                "opened_at": self._random_date(730, 30),
                "resolved_at": self._random_date(29, 0),
                "child_incident_count": self.rng.randint(1, 15),
                "is_real": False,
            })

        return real_mis, decoy_mis

    def _synthesize_mis(self, target: int) -> list[dict]:
        """Generate synthetic Major Incidents distributed across categories."""
        mis = []
        cats = self.categories if self.categories else ["Other"]
        services = sorted(self.ent["business_services"]) or ["Core IT"]
        per_cat = max(1, target // len(cats))
        remainder = target - per_cat * len(cats)

        mi_seq = 100000

        for cat in cats:
            count = per_cat + (1 if remainder > 0 else 0)
            remainder -= 1
            scenarios = CATEGORY_MI_SCENARIOS.get(cat, CATEGORY_MI_DEFAULT)

            related_svcs = [s for s, sc in self.ent["service_to_category"].items()
                            if cat in sc]
            if not related_svcs:
                related_svcs = services

            related_groups = [g for g, gc in self.ent["group_to_category"].items()
                              if cat in gc]

            for _ in range(count):
                mi_num = f"MI{mi_seq + len(mis):06d}"
                scenario = self.rng.choice(scenarios)
                svc = self.rng.choice(related_svcs)

                # Some MIs affect multiple services
                n_affected = self.rng.choice([1, 1, 1, 2, 2, 3])
                affected = [svc]
                if n_affected > 1:
                    extras = [s for s in related_svcs if s != svc]
                    if not extras:
                        extras = [s for s in services if s != svc]
                    affected += self.rng.sample(extras,
                                                min(n_affected - 1, len(extras)))

                opened = self._random_date(365, 7)
                # Resolution 1-72 hours after opening
                hours_to_resolve = self.rng.choice([1, 2, 4, 8, 12, 24, 48, 72])

                mis.append({
                    "sys_id": self._make_sys_id("mi-synth", len(mis)),
                    "number": mi_num,
                    "original_ref": None,
                    "short_description": f"{scenario} — affecting {svc}",
                    "state": self.rng.choice(
                        ["Resolved"] * 5 + ["Closed"] * 3 +
                        ["Under Investigation"]),
                    "priority": self.rng.choice(
                        ["1 - Critical"] * 3 + ["2 - High"] * 2),
                    "related_categories": [cat],
                    "affected_services": affected,
                    "responding_group": self.rng.choice(
                        related_groups) if related_groups else None,
                    "opened_at": opened,
                    "resolution_hours": hours_to_resolve,
                    "child_incident_count": self.rng.randint(3, 60),
                    "is_real": True,
                })

        return mis

    def _pick_services(self, categories: list, lo: int, hi: int) -> list[str]:
        """Pick services related to given categories, or random ones."""
        related = set()
        for cat in categories:
            for svc, cats in self.ent["service_to_category"].items():
                if cat in cats:
                    related.add(svc)
        if related:
            n = min(self.rng.randint(lo, hi), len(related))
            return self.rng.sample(sorted(related), n)
        all_svcs = list(self.ent["business_services"]) or ["N/A"]
        return self.rng.sample(all_svcs, min(self.rng.randint(lo, hi), len(all_svcs)))

    # ------------------------------------------------------------------
    # Problems
    # ------------------------------------------------------------------
    def generate_problem_records(self) -> tuple[list[dict], list[dict]]:
        real_probs = []
        for prob_ref in sorted(self.ent["problem_refs"]):
            categories = list(self.ent["problem_to_category"].get(prob_ref, set()))
            prob_number = prob_ref if re.match(r"PRB\d+", str(prob_ref), re.I) else \
                f"PRB{self._seq('prb_real'):07d}"

            real_probs.append({
                "sys_id": self._make_sys_id("prb-real", len(real_probs)),
                "number": prob_number,
                "original_ref": prob_ref,
                "short_description": self._fill(
                    self.rng.choice(PROBLEM_TITLE_TEMPLATES)),
                "state": self.rng.choice(["Known Error", "Root Cause Identified",
                                           "Closed", "Under Investigation"]),
                "priority": self.rng.choice(["2 - High", "3 - Medium", "3 - Medium"]),
                "related_categories": categories,
                "affected_cis": self._pick_cis(categories, 1, 3),
                "workaround_available": self.rng.choice([True, True, False]),
                "related_incident_count": self.rng.randint(2, 30),
                "opened_at": self._random_date(365, 30),
                "is_real": True,
            })

        n_decoys = self._n_decoys("problem", len(real_probs))
        decoy_probs = []
        for i in range(n_decoys):
            fake_cats = [self.rng.choice(self.categories or ["Other"])]
            decoy_probs.append({
                "sys_id": self._make_sys_id("prb-decoy", i),
                "number": f"PRB{7000000 + i:07d}",
                "original_ref": None,
                "short_description": self._fill(
                    self.rng.choice(PROBLEM_TITLE_TEMPLATES)),
                "state": self.rng.choice(["Known Error", "Closed",
                                           "Cancelled", "Under Investigation"]),
                "priority": self.rng.choice(
                    ["2 - High", "3 - Medium", "4 - Low"]),
                "related_categories": fake_cats,
                "affected_cis": [self.rng.choice(
                    list(self.ent["cis"]) or ["N/A"])],
                "workaround_available": self.rng.choice([True, False]),
                "related_incident_count": self.rng.randint(0, 5),
                "opened_at": self._random_date(730, 30),
                "is_real": False,
            })

        return real_probs, decoy_probs

    def _pick_cis(self, categories: list, lo: int, hi: int) -> list[str]:
        related = set()
        for cat in categories:
            for ci, cats in self.ent["ci_to_category"].items():
                if cat in cats:
                    related.add(ci)
        if related:
            n = min(self.rng.randint(lo, hi), len(related))
            return self.rng.sample(sorted(related), n)
        all_cis = list(self.ent["cis"]) or ["N/A"]
        return self.rng.sample(all_cis, min(self.rng.randint(lo, hi), len(all_cis)))

    # ------------------------------------------------------------------
    # Assignment Groups (Agent Directory)
    # ------------------------------------------------------------------
    def generate_group_records(self) -> tuple[list[dict], list[dict]]:
        real_groups = []
        for grp in sorted(self.ent["assignment_groups"]):
            categories = list(self.ent["group_to_category"].get(grp, set()))
            inc_count = len(self.ent["group_incidents"].get(grp, []))

            real_groups.append({
                "sys_id": self._make_sys_id("grp-real", len(real_groups)),
                "name": grp,
                "type": self._infer_group_type(grp),
                "supported_categories": categories,
                "member_count": self.rng.randint(3, 25),
                "active_incident_count": self.rng.randint(0, inc_count // 2 + 1),
                "avg_resolution_hours": round(self.rng.uniform(1.0, 72.0), 1),
                "shift_coverage": self.rng.choice(
                    ["24x7", "Business Hours (9-17)", "Extended (7-22)"]),
                "escalation_level": self._infer_escalation_level(grp),
                "is_real": True,
            })

        n_decoys = self._n_decoys("assignment_group", len(real_groups))
        decoy_groups = []
        used_names = set(self.ent["assignment_groups"])
        for i in range(n_decoys):
            tmpl = self.rng.choice(DECOY_GROUP_TEMPLATES)
            name = self._fill(tmpl)
            while name in used_names:
                name = self._fill(tmpl)
            used_names.add(name)

            decoy_groups.append({
                "sys_id": self._make_sys_id("grp-decoy", i),
                "name": name,
                "type": self.rng.choice(["Support", "Engineering",
                                         "Operations", "Security"]),
                "supported_categories": [self.rng.choice(
                    self.categories or ["Other"])],
                "member_count": self.rng.randint(2, 20),
                "active_incident_count": self.rng.randint(0, 10),
                "avg_resolution_hours": round(self.rng.uniform(2.0, 96.0), 1),
                "shift_coverage": self.rng.choice(
                    ["24x7", "Business Hours (9-17)", "Extended (7-22)"]),
                "escalation_level": self.rng.choice(["L1", "L2", "L3"]),
                "is_real": False,
            })

        return real_groups, decoy_groups

    def _infer_group_type(self, name: str) -> str:
        n = name.lower()
        if any(k in n for k in ["security", "soc", "siem"]):
            return "Security"
        if any(k in n for k in ["network", "noc"]):
            return "Network Operations"
        if any(k in n for k in ["database", "dba"]):
            return "Database"
        if any(k in n for k in ["desktop", "endpoint", "service desk"]):
            return "End User Support"
        if any(k in n for k in ["sre", "platform", "cloud", "infra"]):
            return "Platform Engineering"
        if any(k in n for k in ["app", "dev", "software"]):
            return "Application Support"
        return "Support"

    def _infer_escalation_level(self, name: str) -> str:
        n = name.lower()
        if any(k in n for k in ["l3", "tier 3", "engineering", "sre"]):
            return "L3"
        if any(k in n for k in ["l2", "tier 2", "advanced"]):
            return "L2"
        return "L1"


# ============================================================================
# TAXONOMY & PRIORITY MATRIX BUILDERS
# ============================================================================

def build_category_taxonomy(entities: dict) -> dict:
    """Build a structured category → subcategory taxonomy with stats."""
    taxonomy = {}
    for cat, subcats in sorted(entities["categories"].items()):
        pri_dist = dict(entities["category_to_priority"].get(cat, {}))
        groups = sorted(entities["group_to_category"].items())
        assigned_groups = [g for g, cats in groups if cat in cats]

        taxonomy[cat] = {
            "subcategories": sorted(subcats),
            "priority_distribution": pri_dist,
            "assigned_groups": assigned_groups,
            "related_services": sorted(
                svc for svc, cats in entities["service_to_category"].items()
                if cat in cats),
        }
    return taxonomy


def build_priority_matrix(entities: dict,
                          include_all_priorities: bool = False) -> dict:
    """Build a priority lookup matrix (impact × urgency → priority)."""
    priorities = sorted(entities["priorities"])

    # Inject full P1-P5 range if requested, even when not observed in data
    if include_all_priorities:
        # Detect naming convention from observed priorities (e.g. "P2" vs "2")
        if priorities and priorities[0].upper().startswith("P"):
            full = [f"P{i}" for i in range(1, 6)]
        else:
            full = [str(i) for i in range(1, 6)]
        merged = sorted(set(full) | set(priorities))
        observed = priorities          # keep track of what was actually seen
        priorities = merged
    else:
        observed = priorities

    # Standard ITIL matrix
    matrix = {
        "impact_levels": ["1 - High", "2 - Medium", "3 - Low"],
        "urgency_levels": ["1 - High", "2 - Medium", "3 - Low"],
        "lookup": {
            "1 - High": {
                "1 - High": priorities[0] if priorities else "1",
                "2 - Medium": priorities[0] if priorities else "2",
                "3 - Low": priorities[1] if len(priorities) > 1 else "3",
            },
            "2 - Medium": {
                "1 - High": priorities[0] if priorities else "2",
                "2 - Medium": priorities[1] if len(priorities) > 1 else "3",
                "3 - Low": priorities[2] if len(priorities) > 2 else "3",
            },
            "3 - Low": {
                "1 - High": priorities[1] if len(priorities) > 1 else "3",
                "2 - Medium": priorities[2] if len(priorities) > 2 else "4",
                "3 - Low": priorities[-1] if priorities else "5",
            },
        },
        "priority_definitions": {
            p: _priority_def(p) for p in priorities
        },
        "observed_priorities": observed,
        "available_priorities": priorities,
    }
    return matrix


def _priority_def(pri: str) -> dict:
    """Generate SLA targets per priority level."""
    p = str(pri).strip()
    # Extract numeric component
    num = re.search(r'\d', p)
    level = int(num.group()) if num else 3

    targets = {
        1: {"response_minutes": 15,  "resolution_hours": 4,   "label": "Critical"},
        2: {"response_minutes": 30,  "resolution_hours": 8,   "label": "High"},
        3: {"response_minutes": 60,  "resolution_hours": 24,  "label": "Medium"},
        4: {"response_minutes": 240, "resolution_hours": 72,  "label": "Low"},
        5: {"response_minutes": 480, "resolution_hours": 168, "label": "Planning"},
    }
    return targets.get(level, targets[3])


# ============================================================================
# ASSEMBLY & OUTPUT
# ============================================================================

def assemble_sim_data(incidents: list[dict], entities: dict,
                      gen: DecoyGenerator,
                      include_all_priorities: bool = False) -> dict:
    """Assemble the complete sim_data.json structure."""

    print("[PHASE] Generating Configuration Items...")
    real_cis, decoy_cis = gen.generate_ci_records()

    print("[PHASE] Generating Business Services & Offerings...")
    real_svcs, decoy_svcs, offerings = gen.generate_service_records()

    print("[PHASE] Generating Knowledge Base Articles...")
    real_kbs, decoy_kbs = gen.generate_kb_records()

    print("[PHASE] Generating Major Incidents...")
    real_mis, decoy_mis = gen.generate_mi_records()

    print("[PHASE] Generating Problem Records...")
    real_probs, decoy_probs = gen.generate_problem_records()

    print("[PHASE] Generating Agent Directory...")
    real_groups, decoy_groups = gen.generate_group_records()

    print("[PHASE] Building Taxonomy & Priority Matrix...")
    taxonomy = build_category_taxonomy(entities)
    priority_matrix = build_priority_matrix(entities, include_all_priorities)

    # Shuffle each combined list so real/decoy ordering is randomized
    rng = gen.rng
    all_cis = real_cis + decoy_cis
    rng.shuffle(all_cis)
    all_svcs = real_svcs + decoy_svcs
    rng.shuffle(all_svcs)
    rng.shuffle(offerings)
    all_kbs = real_kbs + decoy_kbs
    rng.shuffle(all_kbs)
    all_mis = real_mis + decoy_mis
    rng.shuffle(all_mis)
    all_probs = real_probs + decoy_probs
    rng.shuffle(all_probs)
    all_groups = real_groups + decoy_groups
    rng.shuffle(all_groups)

    sim_data = {
        "cmdb": {
            "configuration_items": all_cis,
            "total_count": len(all_cis),
            "real_count": len(real_cis),
            "decoy_count": len(decoy_cis),
        },
        "service_catalog": {
            "business_services": all_svcs,
            "service_offerings": offerings,
            "total_services": len(all_svcs),
            "real_services": len(real_svcs),
            "decoy_services": len(decoy_svcs),
            "total_offerings": len(offerings),
        },
        "knowledge_base": {
            "articles": all_kbs,
            "total_count": len(all_kbs),
            "real_count": len(real_kbs),
            "decoy_count": len(decoy_kbs),
        },
        "major_incidents": {
            "records": all_mis,
            "total_count": len(all_mis),
            "real_count": len(real_mis),
            "decoy_count": len(decoy_mis),
        },
        "problems": {
            "records": all_probs,
            "total_count": len(all_probs),
            "real_count": len(real_probs),
            "decoy_count": len(decoy_probs),
        },
        "agent_directory": {
            "assignment_groups": all_groups,
            "total_count": len(all_groups),
            "real_count": len(real_groups),
            "decoy_count": len(decoy_groups),
        },
        "category_taxonomy": taxonomy,
        "priority_matrix": priority_matrix,
        "generation_metadata": {
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "source_incident_count": len(incidents),
            "seed": gen.rng.getstate()[1][0],  # Approximate seed trace
            "entity_counts": {
                "configuration_items":  {"real": len(real_cis),    "decoy": len(decoy_cis)},
                "business_services":    {"real": len(real_svcs),   "decoy": len(decoy_svcs)},
                "service_offerings":    {"total": len(offerings)},
                "kb_articles":          {"real": len(real_kbs),    "decoy": len(decoy_kbs)},
                "major_incidents":      {"real": len(real_mis),    "decoy": len(decoy_mis)},
                "problems":             {"real": len(real_probs),  "decoy": len(decoy_probs)},
                "assignment_groups":    {"real": len(real_groups), "decoy": len(decoy_groups)},
            },
            "decoy_ratios_used": DECOY_RATIOS,
        },
    }

    return sim_data


def print_final_summary(sim_data: dict):
    meta = sim_data["generation_metadata"]
    counts = meta["entity_counts"]
    print("\n" + "=" * 60)
    print("GENERATION COMPLETE — sim_data.json")
    print("=" * 60)
    print(f"  Source incidents:     {meta['source_incident_count']}")
    print(f"  Generated at:        {meta['generated_at']}")
    print("-" * 60)
    for etype, vals in counts.items():
        if "real" in vals:
            total = vals["real"] + vals.get("decoy", 0)
            print(f"  {etype:25s}  real={vals['real']:>5d}  "
                  f"decoy={vals.get('decoy', 0):>5d}  total={total:>5d}")
        else:
            print(f"  {etype:25s}  total={vals['total']:>5d}")
    print("=" * 60)


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Generate simulated ITSM environment data (sim_data.json)")
    parser.add_argument("--input", "-i", default=DEFAULT_INPUT,
                        help="Path to synthetic_incidents.json")
    parser.add_argument("--output", "-o", default=DEFAULT_OUTPUT,
                        help="Output path for sim_data.json")
    parser.add_argument("--decoy-ratio", "-r", type=float, default=2.0,
                        help="Global decoy-to-real ratio (default: 2.0)")
    parser.add_argument("--seed", "-s", type=int, default=42,
                        help="Random seed for reproducibility")
    parser.add_argument("--strip-labels", action="store_true",
                        help="Remove is_real labels (for blind evaluation)")
    parser.add_argument("--include-all-priorities", action="store_true",
                        help="Inject P1-P5 into priority matrix even if not observed in data")
    parser.add_argument("--ci-count", type=int, default=None,
                        help="Target synthetic CI count (default: 137)")
    parser.add_argument("--kb-count", type=int, default=None,
                        help="Target synthetic KB article count (default: 577)")
    parser.add_argument("--mi-count", type=int, default=None,
                        help="Target synthetic Major Incident count (default: 271)")
    args = parser.parse_args()

    # Update global ratios if custom ratio supplied
    if args.decoy_ratio != 2.0:
        for key in DECOY_RATIOS:
            DECOY_RATIOS[key] = args.decoy_ratio

    # Override synthetic targets if custom counts supplied
    if args.ci_count is not None:
        SYNTHETIC_TARGETS["ci"] = args.ci_count
    if args.kb_count is not None:
        SYNTHETIC_TARGETS["kb_article"] = args.kb_count
    if args.mi_count is not None:
        SYNTHETIC_TARGETS["major_incident"] = args.mi_count

    rng = random.Random(args.seed)

    # Step 1: Load
    incidents = load_incidents(args.input)

    # Step 2: Extract
    entities = extract_entities(incidents)

    # Step 3: Generate
    generator = DecoyGenerator(entities, rng, args.decoy_ratio)
    sim_data = assemble_sim_data(incidents, entities, generator,
                                  args.include_all_priorities)

    # Step 4: Optionally strip ground truth labels
    if args.strip_labels:
        print("[INFO] Stripping is_real labels for blind evaluation...")
        _strip_labels_recursive(sim_data)

    # Step 5: Save
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(sim_data, f, indent=2, default=str)

    print_final_summary(sim_data)
    print(f"\n[SAVED] {args.output}  "
          f"({os.path.getsize(args.output) / 1024 / 1024:.1f} MB)\n")


def _strip_labels_recursive(obj):
    """Recursively remove 'is_real' keys from all nested dicts/lists."""
    if isinstance(obj, dict):
        obj.pop("is_real", None)
        for v in obj.values():
            _strip_labels_recursive(v)
    elif isinstance(obj, list):
        for item in obj:
            _strip_labels_recursive(item)


if __name__ == "__main__":
    main()