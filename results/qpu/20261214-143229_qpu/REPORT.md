# Hardware run (ibm_fez)

E_FCI = -1.996150 Ha, E_HF = -1.829137 Ha, L* (primary) = not defined (degenerate fit; see docs/research_plan.md)

| circuit | 2q gates | E (Ha) | std | E - E_FCI (mHa) | noiseless E - E_FCI (mHa) | sector weight | noiseless |
|---|---|---|---|---|---|---|---|
| hf | 0 | -1.83177 | 0.00870 | 164.4 | 167.0 | 0.962 | 1.000 |
| l=1 | 14 | -1.75372 | 0.01633 | 242.4 | 124.1 | 0.738 | 1.000 |
| l=2 | 27 | -1.80303 | 0.01679 | 193.1 | 89.7 | 0.715 | 0.999 |
| l=3 | 46 | -1.64736 | 0.01782 | 348.8 | 61.7 | 0.686 | 0.990 |
| l=4 | 65 | -1.65807 | 0.01817 | 338.1 | 34.6 | 0.603 | 0.982 |
| l=5 | 84 | -1.58361 | 0.01771 | 412.5 | 26.5 | 0.575 | 0.984 |
| l=6 | 102 | -1.54755 | 0.01831 | 448.6 | 14.9 | 0.548 | 0.988 |

Lowest measured energy at l=2.

Energies are of the raw (not post-selected) encoder states; sector weights come from Z-basis counts.
