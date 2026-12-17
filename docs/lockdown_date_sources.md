# India COVID-19 lockdown dates: sources for indicator variables

Compiled by a research subagent from web sources, 16 Dec 2026. Secondary sources only: **no MHA order or state order was opened**, and 2021 state dates come from news roundups. Verify against primary orders or OxCGRT before relying on them.

## 2020 national phases
| Phase | Start | End | Source |
|---|---|---|---|
| Lockdown 1 | 25 Mar 2020 | 14 Apr | https://en.wikipedia.org/wiki/COVID-19_lockdown_in_India (MHA guidelines: https://mha.gov.in/sites/default/files/Guidelines.pdf, not opened) |
| Lockdown 2 | 15 Apr | 3 May | same |
| Lockdown 3 | 4 May | 17 May | MHA order 1 May 2020 (URL taken from Wikipedia, not opened) |
| Lockdown 4 | 18 May | 31 May | Wikipedia, citing LiveMint/NDMA |
| Unlock 1.0 | 1 Jun | 30 Jun | Wikipedia (services resumed in phases from 8 Jun) |
| Unlock 2.0 / 3.0 | 1 Jul to 31 Jul / 1 Aug to 31 Aug | | Wikipedia |
| Unlock 4.0 / 5.0 / 6.0 | 1 Sep / 1 Oct / 1 Nov | 30 Sep / 31 Oct / 30 Nov | MHA orders (not opened): MHAOrder_Unlock4_29082020.pdf, MHAOrderDt_30092020.pdf, MHAOrderDt_27102020.pdf |

Janata Curfew: 22 Mar 2020. After 31 May, lockdown stayed only in containment zones.

## State lockdowns before 25 Mar 2020
All from news articles cited on https://en.wikipedia.org/wiki/Indian_local_government_response_to_the_COVID-19_pandemic. Most ran to 31 Mar and were absorbed into the national lockdown.
Odisha 21-22 Mar; Rajasthan announced 21 Mar; UP 22 Mar (15 districts); Delhi 23 Mar; Punjab announced 22 Mar, curfew from 23/24 Mar; Telangana announced 22 Mar; Maharashtra curfew 23 Mar; Bihar announced 22 Mar; Gujarat 23/24 Mar; West Bengal 23 Mar (Kolkata), 24 Mar (statewide); Karnataka 24 Mar; Haryana 24 Mar; Kerala 24 Mar. Others not verified one by one.

## 2021 second wave (no national lockdown)
Sources: BT = Business Today 25 May 2021 (https://www.businesstoday.in/current/economy-politics/covid-19-2nd-wave-lockdown-curbs-extended-in-bihar-up-uttarakhand-rajasthan/story/439913.html); FPJ = Free Press Journal 9 May 2021 (https://www.freepressjournal.in/india/covid-19-full-list-of-statesuts-under-lockdown-or-curfew); OM = Onmanorama (https://www.onmanorama.com/news/india/2021/05/04/covid-wave-brings-states-under-lockdown-a-quick-guide.html).

| State | Start | End / easing | Type | Source |
|---|---|---|---|---|
| Delhi | 19 Apr | 31 May; phased easing from 7 Jun | Full | BT, OM |
| Haryana | 3 May | 31 May, then to 14 Jun with easing | Full | BT, OM |
| Rajasthan | 10 May | 24 May, extended to 8 Jun | Full | FPJ, BT, OM |
| West Bengal | 5 May partial; 16 May complete | 30 May; restrictions to 15 Jun | Partial then full | FPJ, BT, OM |
| Bihar | 4 or 5 May (sources differ) | 15 May, extended; lifted 9 Jun | Full | FPJ, BT, OM |
| Odisha | 5 May | 19 May, extended to 17 Jun | Full | FPJ, OM |
| Tamil Nadu | 10 May | 24 May, extended to 14 Jun | Full | FPJ, OM |
| Karnataka | 10 May | 24 May, extended to 14 Jun | Full | FPJ, BT, OM |
| Kerala | not found | to 16 Jun | Full | FPJ, BT, OM |
| Telangana | not found | to 19 Jun | Full | BT, OM |
| Andhra Pradesh | not found | daily curfew to 10 Jun | Partial | FPJ, BT, OM |
| Maharashtra | 4 Apr (weekend lockdown + night curfew) | 15 May, 1 Jun, then 15 Jun | Lockdown-like | FPJ, BT, OM; Wikipedia |
| Uttar Pradesh | not found | 31 May; night curfew and weekend lockdown stayed | Partial | FPJ, BT, OM |
| Punjab | not found | 31 May, then 15 Jun | Night curfew, restrictions | BT, OM |
| Gujarat | not found | night curfew in 36 cities to 28 May; renewed 4 Jun | Partial | BT, OM |
| Madhya Pradesh | not found | 15 May, 31 May, then 15 Jun | Curfew, some districts | FPJ, BT, OM |
| Chhattisgarh | not found | 31 May, then further orders | Lockdown (28 districts) | BT, OM |
| Jharkhand | not found | 13 May, 27 May, then 16 Jun | Lockdown-like | FPJ, BT, OM |
| Assam | 12 May | 15 days from each; to 15 Jun | Partial | BT, OM |
| Uttarakhand | not found | 1 Jun, then 15 Jun | Strict curfew | BT, OM |
| Himachal Pradesh | 7 May | 17 May, 31 May, then 14 Jun | Curfew | FPJ, BT, OM |

Others (end dates only): Goa (7 May start, to 14 Jun), Puducherry (14 Jun), Chandigarh (9 Jun), J&K (31 May).

## OxCGRT (machine-readable option)
- Repo: https://github.com/OxCGRT/covid-policy-dataset, licence CC BY 4.0, v1 (June 2023) is the final version.
- Subnational data is in the compact, simplified, fullwithnotes and raw files. C2 (workplace closing) and C6 (stay-at-home) are in the containment group.
- India 2021 state coverage: Oxford BSG paper BSG-WP-2022-049, Jan 2021 to Sep 2022: https://www.bsg.ox.ac.uk/research/publications/indian-state-level-policy-responses-covid-19-during-second-wave
- **Not confirmed:** whether India has 2020 subnational rows, and the exact file path.

## Caveats
- Conflicts: Bihar start 4 vs 5 May; Gujarat night curfew end 28 May vs renewed 4 Jun.
- Many 2021 start dates are "not found" in the roundups. End dates are as of each article's date, since most states extended repeatedly.
- Local (district-level) lockdowns are not separated out.
