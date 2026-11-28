# LinkedIn posts: hypothesis tests series

Shared example in every video: checkout redesign, baseline conversion 10%, α 0.05, power 80%,
MDE +1 pp, do-no-harm margin 0.5 pp. Sample sizes come from the `abtest` package
(`sample_size_proportions`, `sample_size_noninferiority`).

Upload the matching `*_thumbnail.png` as the custom thumbnail; the first frame shows empty blocks.

---

## Episode 1: Two-sided test (`ht_1_two_sided.mp4`)

Same A/B test, three different questions, three very different sample sizes.

Episode 1 of 3: the two-sided test.

The question: "Did the new checkout change conversion, up or down?"

→ H₀: B − A = 0. H₁: B − A ≠ 0.
→ α is split over both tails (2.5% each), so the bar is z = 1.96.
→ To detect a +1 pp lift from a 10% baseline with 80% power: 14,751 users per arm.

Why it's the default: Optimizely, GrowthBook and Statsig all report two-sided results out of
the box. It sees wins and harms alike.

The trap: "not significant" is not "no harm". A two-sided test never proves B is safe.
That needs its own test (episode 3).

Next: the one-sided test, same question with 21% fewer users.

#ABTesting #Experimentation #Statistics #DataScience #ProductAnalytics

---

## Episode 2: One-sided test (`ht_2_one_sided.mp4`)

Episode 2 of 3: the one-sided test.

The question changes slightly: "Is the new checkout better?"

→ H₀: B − A ≤ 0. H₁: B − A > 0.
→ All of α sits in one tail, so the bar drops from z = 1.96 to 1.645.
→ Same +1 pp MDE, same 80% power: 11,620 users per arm, 21% fewer than two-sided.

Use it when you only act if B wins: a drop and "no change" lead to the same call (keep A).

The traps:
1. Choose the direction before launch. Picking the tail after peeking at the data doubles
   your false-positive rate to 10%.
2. It cannot see a drop. Pair it with guardrail metrics.

Next: the do-no-harm test, where the sample size gets surprising.

#ABTesting #Experimentation #Statistics #DataScience

---

## Episode 3: Do-no-harm test (`ht_3_do_no_harm.mp4`)

Episode 3 of 3: the do-no-harm (non-inferiority) test.

Sometimes you don't need B to win. You need proof it doesn't hurt: a faster page, a refactor,
a cheaper model, or a guardrail metric on any launch.

The question: "Is B no worse than A by more than 0.5 pp?"

→ H₀: B − A ≤ −0.5 pp (harmful). H₁: B − A > −0.5 pp (harm ruled out).
→ Beat the margin, not zero.
→ With a 0.5 pp margin and a truly neutral B: 44,515 users per arm. 3× the two-sided test.

That 3× is a worst case. Sample size scales with 1 / margin², so the levers are big:
• Accept a 1 pp margin → 11,129 per arm
• Expect a small win (+0.25 pp) → 20,004
• CUPED removing 30% of variance → 31,160

The trap: agree the margin with the business before launch and never widen it after.
Keep 2–3 real guardrails and just monitor the rest.

This is how Spotify ships: success metrics get a superiority test, guardrails get a
non-inferiority test, and a change ships only if one success metric wins and no guardrail
shows harm. Eppo supports the same idea through guardrail cutoffs.

#ABTesting #Experimentation #NonInferiority #Statistics #DataScience

---

## Recap (`ht_4_recap.mp4`, 30s)

Two-sided, one-sided or do-no-harm? Pick by the decision you'll make, then size the test.

→ Any change, up or down, would change the call → two-sided (14,751 per arm)
→ You only ship if B is better → one-sided (11,620, 21% fewer)
→ B must not hurt → do-no-harm (44,515 at a 0.5 pp margin, far less with a wider margin or CUPED)

Same example throughout: 10% baseline, α 0.05, power 80%.

#ABTesting #Experimentation #Statistics

---

## Sources (for comments or a follow-up post)

- Spotify, risk-aware product decisions: https://engineering.atspotify.com/2024/03/risk-aware-product-decisions-in-a-b-tests-with-multiple-metrics
- Paper: https://arxiv.org/abs/2402.11609
- Eppo, non-inferiority tests: https://docs.geteppo.com/guides/advanced-experimentation/non-inferiority-tests/
- Optimizely, two-tailed tests in Stats Engine: https://support.optimizely.com/hc/en-us/articles/4410284003341
- GrowthBook, one- vs two-tailed: https://www.growthbook.io/insights/one-tailed-vs-two-tailed-test
- Statsig, one-sided test option: https://docs.statsig.com/experiments/statistical-methods/methodologies/one-sided-test
- Georgiev, non-inferiority margins: https://www.analytics-toolkit.com/glossary/non-inferiority-margin/
