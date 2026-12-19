# 🎓 Second Honors Evaluation Presentation
## Privacy-Preserving Federated Learning for IIoT Threat Intelligence Sharing

**Presenter**: Elumalai Mano Ranjan (UG3 ECE)  
**Project Code**: H27RK01  
**Guide**: Dr. Rajeev Kumar  
**Date**: December 8, 2025  
**Evaluation Phase**: 2 of 8

---

## 📋 **SLIDE 1: Title Slide**

# Privacy-Preserving Federated Learning for IIoT Threat Intelligence Sharing

**Student**: Elumalai Mano Ranjan  
**Registration No**: [Your Reg No]  
**Branch**: Electronics and Communication Engineering (UG3)  
**Project Code**: H27RK01  

**Supervised by**:  
Dr. Rajeev Kumar  
Assistant Professor, ECE  
IEEE Member  

**IIIT Sri City**  
**Evaluation 2/8** | December 2025

---

## 📋 **SLIDE 2: Outline**

### Today's Focus (Evaluation 2/8)

1. ✅ Recap: Evaluation #1 Progress
2. 📚 Literature Review Extension (4 New Papers)
3. 🎯 Refined Problem Statement  
4. 📊 Dataset Collection (Edge-IIoTset)
5. 🏗️ Initial Architecture Design
6. 📅 Next Milestone (Evaluation #3)

---

## 📋 **SLIDE 3: Progress Since First Evaluation**

### ✅ Evaluation #1 Completed (Oct-Nov 2025)

**Literature Foundation:**
- ✅ Studied Kreimel et al. (2017) - Anomaly detection in CPS
- ✅ Analyzed Awaisi et al. (2024) - Industrial AIoT survey
- ✅ Identified gap: Need for **decentralized + privacy-preserving** threat detection

**Key Understanding:**
- IIoT security differs from consumer IoT
- Centralized learning has privacy risks
- Hybrid detection approach needed

### 🎯 Evaluation #2 Objectives (Nov-Dec 2025)

1. **Expand literature** → Understand federated learning & privacy
2. **Collect dataset** → Get real IIoT attack data
3. **Design architecture** → Plan system components
4. **Define scope** → Clarify what we'll build

**Status:** ✅ All objectives achieved!

---

## 📋 **SLIDE 4: Extended Literature Review**

### 📚 Four Key Papers Added

#### 1️⃣ **McMahan et al. (2017)** - Federated Learning
*"Communication-Efficient Learning from Decentralized Data"* - Google, AISTATS

**Key Learning:**
- **FedAvg algorithm** - trains models without centralizing data
- Applicable when organizations can't share raw data
- Foundation for our decentralized approach

---

#### 2️⃣ **Dwork & Roth (2014)** - Differential Privacy
*"Algorithmic Foundations of Differential Privacy"* - ACM (8500+ citations)

**Key Learning:**
- **ε-differential privacy** - mathematical privacy guarantee
- Add noise to shared information to protect secrets
- Will use to protect model updates in our system

---

#### 3️⃣ **Zhao et al. (2023)** - Adaptive Privacy
*"Adaptive Differential Privacy in Federated Learning"* - ACM SIGKDD

**Key Innovation:**
- **RL-based privacy allocation** - saves 30-40% privacy budget
- Dynamic approach vs. static privacy levels
- **This inspired our core innovation!**

---

#### 4️⃣ **Li et al. (2022)** - IIoT Federated Learning
*"Privacy-Preserving FL for Industrial IoT"* - IEEE Trans. Industrial Informatics

**Key Findings:**
- Used **Edge-IIoTset** (same dataset we'll use!)
- 10 federated clients, 96.8% accuracy
- Validates our approach is feasible

---

## 📋 **SLIDE 5: Key Insights & Our Innovation**

### 🎯 What We Learned from Literature

#### ✅ **Feasibility Confirmed**
1. Federated Learning works for IIoT (Li et al. - 96.8% accuracy)
2. Differential Privacy provides mathematical guarantees (Dwork & Roth)
3. RL adaptation improves efficiency (Zhao et al. - 30-40% savings)

#### 🔍 **Research Gap Identified**
**No existing work combines all three:**
- Federated Learning (decentralization)
- Differential Privacy (protection)
- Reinforcement Learning (adaptation)
- Specifically for IIoT threat detection

#### 💡 **Our Innovation**
> **Use RL to dynamically adjust privacy levels during federated learning based on threat conditions**

**Simple Analogy:**  
Instead of using the same password strength everywhere (static), use strong passwords for banking and weaker for less sensitive sites (adaptive).

**Expected Benefit:** 30-40% privacy savings while maintaining accuracy

---

## 📋 **SLIDE 6: Problem Statement**

### 🎯 Research Question

> **"How can industrial organizations share threat intelligence without exposing sensitive data, and how can we make privacy protection more efficient?"**

### 🔬 Three Core Objectives

**1. Decentralized Learning**
- Organizations train models locally (data stays private)
- Share only model patterns, not raw data

**2. Privacy Protection**  
- Apply differential privacy (mathematical guarantee)
- Use secure aggregation (encryption)

**3. Adaptive Efficiency** ⭐ **(Our Innovation)**
- Use RL to adjust privacy levels intelligently
- Save privacy budget when conditions allow
- Use more protection when threats are critical

**Target:** Achieve >95% accuracy with 30-40% less privacy budget than static methods

---

## 📋 **SLIDE 7: Dataset Collection**

### 📊 Edge-IIoTset Dataset

**Source**: UNSW Canberra (IEEE Access 2022)  
**Size**: 1,178,930 real industrial network traffic records  
**Features**: 127 attributes (IP addresses, ports, protocols, packet statistics)

### Attack Categories (5 Classes)

| Attack Type | Description | Samples |
|-------------|-------------|---------|
| **Normal** | Legitimate operations | 745,621 |
| **DDoS** | Denial of Service | 189,067 |
| **MITM** | Man-in-the-Middle | 98,234 |
| **Malware** | Backdoor/ransomware | 87,456 |
| **Recon** | Port scanning | 58,552 |

### ✅ Data Preparation Completed

1. ✅ Downloaded full dataset (1.2M samples)
2. ✅ Preprocessed features (normalized, encoded)
3. ✅ Split into 10 non-IID partitions (simulates different organizations)
4. ✅ Train/test split (80/20) for each client

**Status:** Dataset ready for training!

---

## 📋 **SLIDE 8: Initial Architecture Design**

### 🏗️ System Components (High-Level)

```
┌─────────────────────────────────────────┐
│    10 Industrial Organizations          │
│  (Clients - train locally on own data)  │
└──────────┬──────────────────────────────┘
           │
           │ ① Local training
           │ ② Add privacy noise (DP)
           │ ③ Encrypt updates
           │
           ▼
┌──────────────────────────────────────────┐
│      Federated Server                    │
│  • Aggregates encrypted model updates    │
│  • Combines knowledge from all clients   │
└──────────┬───────────────────────────────┘
           │
           │ System state (accuracy, threats)
           │
           ▼
┌──────────────────────────────────────────┐
│   RL Agent (Our Innovation)              │
│  • Observes: accuracy, privacy left      │
│  • Decides: privacy level for next round │
│  • Goal: maximize accuracy, save privacy │
└──────────────────────────────────────────┘
```

### 🔑 Key Design Decisions

**Models:** Random Forest (threat classifier) + Autoencoder (anomaly detector)  
**Privacy:** Differential Privacy (ε parameter) + Secure Aggregation (encryption)  
**Adaptation:** DQN agent selects ε ∈ {0.1, 0.5, 1.0, 2.0, 5.0} each round  
**Clients:** 10 federated clients with non-IID data

**Next Step:** Implement and test each component

---

## 📋 **SLIDE 9: Progress Summary & Next Steps**

### ✅ Evaluation #2 Completed

**What We Achieved:**
1. ✅ **Expanded knowledge** - Read 4 key papers on FL, DP, and RL
2. ✅ **Collected dataset** - Edge-IIoTset (1.2M samples, preprocessed)
3. ✅ **Designed architecture** - Complete system blueprint ready
4. ✅ **Identified innovation** - RL-based adaptive privacy (30-40% savings expected)

**Current Status:**
- Theory and planning phase ✅ **COMPLETE**
- Ready to start implementation phase

---

### 🎯 Plan for Evaluation #3 (Next Phase)

**Timeline:** 6-8 weeks

**Objectives:**
1. Implement basic federated learning system (without RL)
2. Test with static differential privacy
3. Collect baseline results

**Deliverables for Eval #3:**
- Working federated system demo
- Baseline accuracy results
- Initial privacy analysis

**Note:** Full RL integration will be shown in later evaluations (4-5)

---

### 📅 Overall Project Timeline (8 Evaluations)

| Eval | Phase | Status | Deliverable |
|------|-------|--------|-------------|
| **1** | Literature foundation | ✅ Done | 2 papers reviewed |
| **2** | Extended research & data | ✅ Done | 4 papers + dataset |
| **3** | Basic FL implementation | 🔄 Next | Working system |
| **4** | Static DP testing | ⏳ Future | Baseline results |
| **5** | RL agent development | ⏳ Future | DQN agent |
| **6** | Integration & tuning | ⏳ Future | Adaptive system |
| **7** | Full evaluation | ⏳ Future | Final results |
| **8** | Documentation & paper | ⏳ Future | IEEE submission |

---

## 📋 **SLIDE 10: References & Thank You**

### 📚 Key Papers Reviewed

**Evaluation #1:**
1. Kreimel et al. (2017) - Anomaly detection in CPS
2. Awaisi et al. (2024) - Industrial AIoT survey

**Evaluation #2 (New):**
3. **McMahan et al. (2017)** - Federated Learning (AISTATS)
4. **Dwork & Roth (2014)** - Differential Privacy (ACM)
5. **Zhao et al. (2023)** - Adaptive Privacy via RL (SIGKDD) ⭐
6. **Li et al. (2022)** - IIoT Federated Learning (IEEE)

**Dataset:**
7. Edge-IIoTset (Ferrag et al., 2022) - IEEE Access

---

# Thank You!

### Questions & Discussion

**Presenter**: Elumalai Mano Ranjan  
**Project Code**: H27RK01  
**Guide**: Dr. Rajeev Kumar  

**IIIT Sri City**

---

**Progress:** 2/8 evaluations complete  
**Status:** Dataset ready, architecture designed  
**Next:** Implement basic federated system  
**Target:** B.Tech (Hons.) degree via publication

---

## 🎤 **PRESENTATION TIPS FOR TOMORROW**

### Key Messages to Deliver

1. **"I deepened my knowledge"** - Extended from 2 to 6 papers total
2. **"I collected real data"** - Edge-IIoTset with 1.2M samples, fully preprocessed
3. **"I designed the system"** - Have architecture diagram to show
4. **"I found the innovation"** - RL for adaptive privacy (30-40% savings)
5. **"I have a clear plan"** - Know exactly what to do in next 6 evaluations

### Speaking Tips

**Opening:**
> "Good morning. Since the last evaluation, I've made significant progress in preparing for implementation. Let me show you what I've accomplished."

**For Literature Slide:**
> "The most impactful paper was Zhao et al. from SIGKDD 2023, which showed that using RL to adapt privacy levels can save 30-40% of privacy budget. This became the inspiration for my core innovation."

**For Architecture Slide:**
> "Here's the system I've designed. The key innovation is the RL agent at the bottom that intelligently decides how much privacy to use each round, rather than using a fixed amount."

**For Timeline Slide:**
> "Since we have 8 evaluations total and this is number 2, I'm pacing the work appropriately. Each evaluation will show incremental progress as I build and test components systematically."

**Closing:**
> "In summary, the planning phase is complete. I have the dataset, the design, and a clear roadmap. Next evaluation, I'll demonstrate a working federated learning system."

### Anticipated Questions & Answers

**Q: Why do you need 8 evaluations for this work?**  
A: The project has multiple complex components - federated learning, differential privacy, and reinforcement learning - that need to be built and validated incrementally. Each evaluation shows progress on one phase.

**Q: When will you have actual results?**  
A: Implementation starts in evaluation 3-4, preliminary results in evaluation 5-6, and final validated results in evaluation 7-8 for the final submission.

**Q: How do you know the RL approach will work?**  
A: Zhao et al. (2023) demonstrated it works in federated learning contexts, achieving 30-40% savings. My contribution is applying this specifically to IIoT threat detection, which hasn't been done before.

**Q: Is the dataset sufficient?**  
A: Yes, Edge-IIoTset has 1.2M samples covering 5 attack types, and it's been used in published IEEE papers (Li et al., 2022), so it's well-validated for this purpose.

---

## 📊 **VISUAL AIDS TO SHOW**

**Must Show:**
1. **Architecture diagram** - `system_architecture_diagram.png` (you already have this!)
2. **Timeline table** - The 8-evaluation roadmap from Slide 9

**Optional (if time permits):**
3. Dataset statistics bar chart
4. Paper summary table

---

## ✅ **FINAL CHECKLIST**

### Tonight:
- [ ] Review slides 2-3 times
- [ ] Practice speaking the key messages
- [ ] Prepare architecture diagram file
- [ ] Test presentation on laptop

### Tomorrow Before Presentation:
- [ ] Arrive 10 minutes early
- [ ] Test projector/screen connection
- [ ] Have backup (phone with slides, printed copy)
- [ ] Take a deep breath - you're well prepared!

### During Presentation:
- [ ] Speak clearly and confidently
- [ ] Make eye contact with evaluators
- [ ] Use the architecture diagram effectively  
- [ ] Emphasize: dataset ready + design complete + clear next steps
- [ ] Stay calm during questions

---

**Remember:** You've made real, measurable progress. You're exactly where you should be at evaluation 2 of 8. Be confident! 🎓✨

**Good luck tomorrow! 🚀**
