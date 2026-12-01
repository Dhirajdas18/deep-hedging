# Choice rule for the training source and risk setting (fixed before the run)

Fixed on 2026-12-01, before `dh report choose` was first run.

- Candidates: training source A (fitted GARCH) or B (5-day block bootstrap of 2007–2014 returns), times the
  five risk settings of finding 4 (mean–variance λ 1 and 4, expected shortfall 95%, entropic γ 1 and 4): 10.
- Each candidate is scored on the 71 real month-ends of 2015–2020 only: the call plus put book with that
  hedge, after 2026 futures and option costs, per month, in % of NIFTY.
- Worst fall: the largest drop of the running sum of monthly results from its previous high.
- Keep candidates whose average month is above zero and whose worst fall is at most 2 years of their own
  average profit (24 × the monthly average). Among them, choose the highest average month; if two are equal
  to 3 decimals, the smaller worst fall. If none qualify, choose the smallest worst fall.
- Reported beside, not used to choose: the delta-band book (0.03 call, 0.01 put) on the same months.
- The chosen hedge is then tested once on 2021–2026 (topic 6) by a rule pushed before that run.
