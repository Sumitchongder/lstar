# Hardware run (ibm_marrakesh)

E_FCI = -1.996150 Ha, E_HF = -1.829137 Ha, L* (primary) = not defined (degenerate fit; see docs/research_plan.md)

| circuit | 2q gates | E (Ha) | std | E - E_FCI (mHa) | noiseless E - E_FCI (mHa) | sector weight | noiseless |
|---|---|---|---|---|---|---|---|
| hf | 0 | -1.83360 | 0.00945 | 162.5 | 167.0 | 0.942 | 1.000 |
| l=1 | 14 | -1.72708 | 0.03049 | 269.1 | 124.1 | 0.463 | 1.000 |
| l=2 | 27 | -1.65635 | 0.02827 | 339.8 | 89.7 | 0.517 | 0.999 |
| l=3 | 46 | -1.69557 | 0.02632 | 300.6 | 61.7 | 0.433 | 0.990 |
| l=4 | 65 | -1.52402 | 0.02674 | 472.1 | 34.6 | 0.449 | 0.982 |
| l=5 | 84 | -1.58547 | 0.02676 | 410.7 | 26.5 | 0.478 | 0.984 |
| l=6 | 102 | -1.48252 | 0.02882 | 513.6 | 14.9 | 0.458 | 0.988 |

Lowest measured energy at l=1.

Energies are of the raw (not post-selected) encoder states; sector weights come from Z-basis counts.
