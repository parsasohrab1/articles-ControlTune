# TRL assessment — ControlTune

**Level reached: TRL 5** (component validation in a relevant environment on public industrial identification records).

Evidence:
- DaISy steamgen/CSTR/evaporator records used end-to-end.
- 18 eligible loops; ensemble matched nominal gains in 10; robust cost better>5% in 2, worse in 3.
- pytest covers DaISy load, ARX and PI tuning smoke.

Limits: closed-loop results are simulations on identified linear ARX models.
