# ServiceNow ITSM - Incident Management Reference
## Extracted from ServiceNow Zurich Documentation

**Date Extracted:** February 9, 2026  
**Source:** servicenow-zurich-it-service-management-enus-compressed-pages-2.pdf

---

## 1. INCIDENT MANAGEMENT OVERVIEW

### Definition
"Incident Management restores normal service operation while minimizing impact to business operations and maintaining quality."

### Purpose
- Identify and log incidents
- Classify and prioritize incidents
- Assign incidents to appropriate users or groups
- Escalate, resolve, and report incidents
- Track incidents until service is restored and issue is resolved

---

## 2. INCIDENT MANAGEMENT WORKFLOW

ServiceNow Incident Management process follows these steps:

### Step 1: Incident Identification
- First step in the life of an incident
- Can be reported through: emails, SMS, phone call, support chats, walk-ups, and applications
- Service desk decides if the issue is truly an incident or if it is a request

### Step 2: Incident Logging
Once identified as an incident, the service desk logs the incident with information such as:
- **Caller** (who reported it)
- **Business service** (what service is affected)
- **Configuration item** (what IT asset is affected)
- **Contact type** (how it was reported)

This includes two key sub-processes:

#### a) Incident Categorization
- **"Incident categorization is a vital step in the incident management process"**
- Categorization involves assigning a **category** and at least **one subcategory** to the incident
- Helps in routing to the right team
- Saves time in troubleshooting
- Improves clarity and granularity of report data

#### b) Incident Prioritization
- **"Incident prioritization is important for SLA response adherence"**
- **Priority of an incident is determined by its impact on users or business and its urgency**
- Priority calculation is used to prioritize work and drive service level agreements

### Step 3: Incident Response
Once identified, categorized, prioritized, and logged, the service desk handles and resolves:

- **Initial diagnosis** - User describes the problem and answers troubleshooting questions
- **Incident escalation** - When incident requires advanced support (on-site technician or certified support staff)
- **Investigation and diagnosis** - Troubleshooting to confirm hypothesis; apply solution (change software settings, apply patch, order new hardware)
- **Resolution and recovery** - Service desk confirms service is restored within stipulated SLA time
- **Incident closure** - Incident is considered closed and process ends

---

## 3. INCIDENT STATES (LIFECYCLE)

The Incident Management process has many states:

| State | Description |
|-------|-------------|
| **New** | Incident is logged but not yet investigated |
| **In Progress** | Incident is assigned and is being investigated |
| **On Hold** | Responsibility shifts temporarily to another entity to provide further information, evidence, or resolution |
| **Resolved** | A satisfactory fix is provided for the incident to ensure it does not occur again |
| **Closed** | Incident is fully closed |

### On Hold Reasons:
- Awaiting Caller
- Awaiting Change
- Awaiting Problem
- Awaiting vendor

**Note:** If the caller updates the incident, the On hold reason field is cleared and the state changes to In Progress.

---

## 4. PRIORITY CALCULATION

### Priority Definition
"Priority is based on impact and urgency, and it identifies how quickly the service desk should address the task."

### Impact Definition
"Impact is a measure of the effect of an incident, problem, or change on business processes."

### Urgency Definition
"Urgency is a measure of how long the resolution can be delayed until an incident, problem, or change has a significant business impact."

### Priority Lookup Matrix (Official ServiceNow Default)

**Priority is calculated according to the following data lookup rules:**

| Impact | Urgency | Priority |
|--------|---------|----------|
| 1 - High | 1 - High | **1 - Critical** |
| 1 - High | 2 - Medium | **2 - High** |
| 1 - High | 3 - Low | **3 - Moderate** |
| 2 - Medium | 1 - High | **2 - High** |
| 2 - Medium | 2 - Medium | **3 - Moderate** |
| 2 - Medium | 3 - Low | **4 - Low** |
| 3 - Low | 1 - High | **3 - Moderate** |
| 3 - Low | 2 - Medium | **4 - Low** |
| 3 - Low | 3 - Low | **5 - Planning** |

**Important Notes:**
- By default, the Priority field is **read-only** and must be set by selecting Impact and Urgency values
- Priority is managed by Data Lookup - set as read-only UI policy
- Administrators can alter priority lookup rules or disable the UI policy to create their own business logic

### Priority Levels
1. **1 - Critical** (P1)
2. **2 - High** (P2)
3. **3 - Moderate** (P3)
4. **4 - Low** (P4)
5. **5 - Planning** (P5)

---

## 5. INCIDENT CATEGORIES AND SUBCATEGORIES

**"The following categories and associated subcategories are in the base system."**

An administrator can add additional categories and subcategories.

### Official ServiceNow Base System Categories:

#### **1. Inquiry / Help**
Subcategories:
- Antivirus
- Email
- Internal Application

#### **2. Software**
Subcategories:
- Email
- Operating System

#### **3. Hardware**
Subcategories:
- CPU
- Disk
- Keyboard
- Memory
- Monitor
- Mouse

#### **4. Network**
Subcategories:
- DHCP
- DNS
- IP Address
- VPN
- Wireless

#### **5. Database**
Subcategories:
- DB2
- MS SQL Server
- Oracle

### Category Purpose
- Helps in routing to the right team
- Saves time in troubleshooting and bringing service to normalcy
- Helps analyze incidents based on classification for proactive Problem Management
- Reduces future incidents through proper classification
- Improves clarity and granularity of report data

---

## 6. KEY INCIDENT FIELDS

Based on the documentation, incidents contain:

### Required/Core Fields:
- **Caller** - User who reported the incident
- **Business Service** - Which business service is affected
- **Configuration Item (CI)** - Which IT asset is affected
- **Contact Type** - How incident was reported (email, phone, portal, etc.)
- **Category** - High-level classification
- **Subcategory** - More specific classification
- **Impact** - Effect on business (High/Medium/Low)
- **Urgency** - Time sensitivity (High/Medium/Low)
- **Priority** - Calculated from Impact × Urgency (1-Critical to 5-Planning)
- **State** - Current status (New, In Progress, On Hold, Resolved, Closed)
- **Assignment Group** - Which team is handling it
- **Assigned To** - Specific person working on it

### Additional Fields (mentioned):
- **On Hold Reason** - Why incident is on hold
- **Additional Comments** - Extra details (mandatory for "Awaiting Caller")
- **Watch List** - Users who receive notifications
- **Short Description** - Brief summary
- **Description** - Detailed problem description
- **Resolution Notes** - How it was resolved
- **Created Date** - When incident was logged
- **Resolved Date** - When incident was resolved
- **Closed Date** - When incident was closed

---

## 7. SLA (SERVICE LEVEL AGREEMENT)

### SLA Purpose
- **"Incident prioritization is important for SLA response adherence"**
- Priority determines SLA response time
- Resolution must occur within stipulated SLA time
- SLA driven by priority level

### SLA Breach
- Occurs when resolution time exceeds SLA deadline
- Based on priority level
- Different priorities have different SLA targets

---

## 8. ASSIGNMENT RULES

### Purpose
- Route incidents to appropriate groups for quick resolution
- Based on categorization
- Can be automated through assignment rules

### Assignment Group
- Team responsible for handling the incident
- Examples: Desktop Support, Network Operations, DBA Team, etc.
- Determined by category and subcategory

---

## 9. ESCALATION

### When Escalation Occurs
- Incident requires advanced support
- Need for on-site technician
- Assistance from certified support staff
- Beyond initial service desk capabilities

### Escalation Process
- Can happen during incident response phase
- Part of investigation and diagnosis
- Moves incident to higher level of support

---

## 10. KEY PERFORMANCE INDICATORS (KPIs)

Mentioned in documentation:
- **Number of reassignments** - How many times incident is sent to different teams
- **Classification accuracy** - Proper incident classification is very important
- **Incident volume by category** - Helps in proactive Problem Management
- **Resolution time** - Time to resolve incidents
- **SLA compliance** - % of incidents resolved within SLA

---

## 11. CONTACT TYPES

How incidents can be reported:
- **Email**
- **SMS**
- **Phone call**
- **Support chats**
- **Walk-ups** (in-person)
- **Applications**
- **Self-Service Portal**
- **Monitoring System** (automated)

---

## 12. INCIDENT MANAGEMENT BENEFITS

ServiceNow Incident Management supports the process by:
- Log incidents in the instance or by sending email
- Classify incidents by impact and urgency to prioritize work
- Assign to appropriate groups for quick resolution
- Escalate as necessary for further investigation
- Resolve the incident and notify the user who logged it
- Use reports to monitor, track, and analyze service levels and improvement

---

## 13. IMPORTANT NOTES FOR DATA VALIDATION

### Priority System
✓ Your synthetic data should use **5 priority levels**: 1-Critical, 2-High, 3-Moderate, 4-Low, 5-Planning
✓ Priority MUST be calculated from Impact × Urgency using the official matrix
✓ Priority field should be read-only (calculated, not manually set)

### Category System
✓ Your synthetic data can use **5 base categories**: Inquiry/Help, Software, Hardware, Network, Database
✓ Each incident MUST have at least ONE subcategory
✓ Administrators can add custom categories (so your additional categories are valid)

### State System
✓ Valid states: New, In Progress, On Hold, Resolved, Closed
✓ Most new incidents start in "New" state
✓ "In Progress" means assigned and being investigated

### Required Fields
✓ Every incident must have: Caller, Category, Subcategory, Impact, Urgency, Priority, State
✓ Business Service and Configuration Item are important but may be "Unknown" initially
✓ Contact Type should be present

---

## 14. COMPARISON TO YOUR SYNTHETIC DATA

### ✅ What Matches ServiceNow Standards:
- Priority levels (you use P1-P5) ✓
- Priority calculation from Urgency × Impact ✓
- Categories exist (Software, Hardware, Network, Database) ✓
- States (New, In Progress, Resolved) ✓
- Assignment groups ✓

### ⚠️ Potential Discrepancies:
- **ServiceNow uses "1-Critical, 2-High, 3-Moderate, 4-Low, 5-Planning"** but you use "P1, P2, P3, P4, P5" (same concept, different naming)
- **ServiceNow doesn't have "Security" category in base system** (but admins can add it, so it's valid)
- **ServiceNow doesn't have "Access" category in base system** (but admins can add it, so it's valid)
- Your "Business Application" subcategory is fine (custom additions are allowed)

### ✓ What's Correct About Your Data:
- You have all required fields
- Priority follows Impact × Urgency logic
- Resolution times vary by priority
- SLA compliance tracking
- Economic costs by priority
- Reassignment and escalation tracking

---

## SUMMARY FOR LLM VALIDATION

**Use this reference to validate:**
1. Are priorities calculated correctly from Impact × Urgency?
2. Do categories match ServiceNow base system or are reasonable custom additions?
3. Are all required fields present?
4. Do incident descriptions sound realistic?
5. Are resolution notes appropriate for the problem?
6. Do assignment groups match categories logically?

**Expected distributions (from ITIL best practices, not in this doc):**
- P1 (Critical): 3-7%
- P2 (High): 12-18%
- P3 (Moderate): 35-45%
- P4 (Low): 25-35%
- P5 (Planning): 8-12%
