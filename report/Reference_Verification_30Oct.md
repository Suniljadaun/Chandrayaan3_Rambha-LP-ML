# Reference verification (30 Oct 2026)

All 11 references in the final report were checked against a publisher, journal or indexing page. Each one is cited in the text, and every citation in the text is in the list.

| # | Reference | Checked against | Result |
|---|---|---|---|
| 1 | Ergun et al. 2015, GRL 42(21), 8846–8853, 10.1002/2015GL065280 | CU Boulder experts record | Verified |
| 2 | Gal & Ghahramani 2016, ICML, PMLR 48, 1050–1059 | proceedings.mlr.press/v48/gal16 | Verified (new) |
| 3 | Hutchinson 2002, Principles of Plasma Diagnostics, 2nd ed., CUP, 10.1017/CBO9780511613630 | Cambridge Core | Verified (new) |
| 4 | ISRO PRADAN, RAMBHA-LP archive | pradan.issdc.gov.in | Data source |
| 5 | Johansson et al. 2017, MNRAS, 10.1093/mnras/stx2369 | arXiv 1709.03874 (authors, title, DOI) | Verified; author list corrected to "Paulsson, J. J. P." |
| 6 | Liu et al. 2023, JGR Space Phys. 128(2), e2022JA030835 | PubMed Central PMC10078120 | Verified |
| 7 | Manju et al. 2025, MNRAS 542(4), 2647–2656, 10.1093/mnras/staf1276 | OUP issue page and ISRO press page | Verified |
| 8 | Manju et al. 2026, MNRAS 546(4), stag077 | OUP article page | Verified (478 to 26 cm⁻³ figures and the 2 September hop date confirmed against the local PDF) |
| 9 | Mott-Smith & Langmuir 1926, Phys. Rev. 28, 727 | Copy of the original paper (UMass Lowell) | Verified |
| 10 | Poppe & Horányi 2010, JGR 115, A08106, 10.1029/2010JA015286 | CU Boulder experts record | Verified (new) |
| 11 | Raissi et al. 2019, J. Comput. Phys. 378, 686–707 | Brown University page | Verified (new) |

The DOIs of Hutchinson 2002, Manju et al. 2026, Poppe & Horányi 2010 and Raissi et al. 2019 were also resolved through Crossref on 30 Oct 2026.

## What each cited claim was checked against (second pass, 30 Oct 2026)

Read directly in the paper's text:
- Liu et al. 2023: regression on simulated needle-probe currents, NorSat-1 application, density about three times too large with beta = 0.5.
- Manju et al. 2026: hop on 2 September, 478 / 26 / 1,100 cm⁻³, -3.9 V on 2 September.
- RAMBHA-LP user manual: rawB photoemission removal by the Johansson et al. 2017 method, 0.1 V steps.

Confirmed only through a search excerpt or abstract. Check the original before relying on these:
- Ergun et al. 2015: "better than 20% accuracy in most conditions" (search excerpt of the paper).
- Manju et al. 2025: 380-600 cm⁻³ and 3,000-8,000 K (abstract via search, also quoted in Manju 2026). Full text was blocked (HTTP 403).

Title and authors confirmed; the general statements cited to them were not checked against the text: Hutchinson 2002, Raissi et al. 2019, Gal & Ghahramani 2016, Mott-Smith & Langmuir 1926, Johansson et al. 2017, Poppe & Horányi 2010.

Removed from the report: Andersson et al. 2015, Karniadakis et al. 2021, Lomidze et al. 2018 and Ranvier & Lebreton 2023, together with the statements that relied on them. Also removed because no source could be found: a plasma potential "near -3 V" attributed to Manju et al. 2025, and "soon after local sunrise" as the reason for low early densities.

## Results rerun on 30 Oct 2026

- Table 11: scripts/14_te_refine_eval.py reproduced every value.
- Table 10: scripts/13_vp_decoupling.py --n-synth 20000 --epochs 90 gave the 22.3%, 11.7% and 12.2% now in the report. An earlier record gave 22.8% and 11.8% for the first and third rows.
- Fisher figures: the original code was not saved. scripts/16_fisher_bound.py recalculates them (1.5%, 92%, factor of 2.5), replacing the earlier 2%, 93% and 3.3.
- Scripts 11, 12 and 15 reproduced their saved tables, 15 within dropout randomness.

Not rerun, and resting on the project record only: the Mars pre-training result (scripts 03 and 04 would overwrite outputs), and the 22.3% and 20.2% log-temperature comparison, for which no script exists.

# Reference expansion (30 Nov 2026)

The supervisor asked for authenticated references for the statements in the introduction and discussion. Eighteen sources were added, giving 29 references. Each one is cited in the text and listed in the references. Every DOI or URL in the list is a clickable link, and every in-text citation links to its entry. Bibliographic details were checked against Crossref, and every link was checked to resolve. The one exception is the PRADAN archive, which refuses scripted requests but opens in a browser. Lecture notes were not used.

| Reference | Checked against | Supports (with the passage read) |
|---|---|---|
| Halekas et al. 2011, PSS 59, 1681 | Abstract and introduction (user-supplied) | No global field ("lacked a strong dipolar magnetic field"); photoelectrons from the surface and surface charging; Apollo-era surface data |
| Choudhary et al. 2016, GRL 43, 10025 | Full text (user-supplied) | Tenuous exosphere; no permanent field; Luna 19/22 500–1000 cm⁻³; Chandrayaan-1 ~300 cm⁻³ |
| Ando et al. 2012, JGR 117(A8) | Full text (user-supplied) | SELENE: no stable ionosphere comparable to Luna 19/22 near the terminator. The article number is not confirmed, so only the volume, issue and DOI are cited. |
| Wieczorek et al. 2023, RiMG 89, 207 | Full text | The dynamo "ceased sometime between ~1.92 and ~0.80 Ga" |
| ISRO 2023a, 2023b (agency pages) | Full page | Soft landing on 23 Aug 2023; 5 cm spherical probe on a 1 m boom on the upper deck; −12 to +12 V in 0.1 V steps |
| Merlino 2007, Am. J. Phys. 75, 1078 | Full text | Exponential retardation region; Te from the slope; current rises above Vp through sheath expansion |
| Whipple 1981, Rep. Prog. Phys. 44, 1197 | Full text | OML is "the largest currents" a sphere collects; sheath-limited currents are smaller (basis for α < 1) |
| Wahlund et al. 2005, GRL 32, L20S09 | Full text | Cassini Langmuir probe; two-electron-component OML fits, one being spacecraft photoelectrons (Te ≈ 0.7 eV) |
| Eriksson et al. 2007, SSR 128, 729 | Full text | Rosetta spherical probes; photoelectrons from the probe and spacecraft dominate in tenuous sunlit plasma |
| Eriksson et al. 2017, A&A 605, A15 | Full text (arXiv 1705.08725) | Cold and warm electron populations seen by the Rosetta probes |
| Engelhardt et al. 2018, A&A 616, A51 | Full text | Two-population sweep fits: "no reliable automatic procedure… uncertainties may be large" |
| Grard 1973, JGR 78, 2885 | Full text | Probe measurements modified by photoemission; photoelectron sheath properties |
| Kingma & Ba 2015; Loshchilov & Hutter 2017; Srivastava et al. 2014 | Full text | Adam; cosine annealing (Eq. 5); dropout |
| Rao 1945 (1992 reprint) | Full text of the reprint | Variance of any unbiased estimate is at least 1/I (Cramér–Rao) |
| Spearman 1904, Am. J. Psychol. 15, 72 | Crossref and a secondary source (Revelle) | Rank correlation. The original paper was not read. |

Rejected: Bhattarai & Mishra 2017 (J Phys Astron, Trade Science Inc), because the publisher is widely listed as predatory and the paper was accepted on the day it was received. Chen and Conde lecture notes were also rejected as not standard sources. AdamW was not cited, because the code uses Adam with an L2 penalty, which the report now calls "L2 regularisation" instead of "weight decay".
