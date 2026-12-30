# CivicSignal AI

**Where should Tempe send its teams?** A city planning prototype that explains call priority, forecasts demand and converts evidence into staff review plans.

Team Civic Signal · Quan Minh Nguyen (Penn/CHOP), Nguyen Vo (Oklahoma State), Anh Bui (Virginia Tech), Nga Vu (Johns Hopkins).

## Start here

1. Extract the ZIP, then open **CivicSignal.html** in a browser. Internet access and installation are unnecessary.
2. Open **City plan**. Start in Downtown / ASU, where all four 2025 demand measures were highest. Select another area and compare the actual counts.
3. Set the number of review slots available to each team. These are adjustable demonstration limits on tasks, not calculated headcounts.
4. Open each application, change the inputs, reveal historical outcomes and add a recommended review to **My plan**. Edit the review status and outcome and download the JSON plan. It stays on your device.
5. Use **SafetyNet** to compare model performance with simple rules and identify when forecasts need review.

**CivicSignal-Poster.pdf** is the 56 × 42 inch poster. The editable PPTX is included. Three unspecified author disciplines remain XXX and need to be filled in before printing.

## How the five applications work

| Application | Inputs and output | Employee decision |
|---|---|---|
| Priority | Recorded historical patterns, input type, reporting line and time. Browser lookup model plus historical original-model group predictions. | Training supervisor reviews similar calls and checks intake guidance. |
| Workforce | Weekday, season, area, shift, recent call and report counts. Forecasts calls and multi-unit calls a week ahead. | Supervisor checks roster, events and backup options. |
| Parks | Earlier public day/night calls, active nights, season. Monthly forecasts and adjustable visit capacity. | Parks lead chooses sites, checks local concerns and logs observed issues. |
| Roads | Earlier crash severity, vulnerable road users, nearby hazard reporting. Quarterly street shortlists. | Traffic engineer verifies crossing conditions and traffic exposure. |
| Community care | Earlier welfare-check counts by area, shift and season. Monthly count model and simulated demand changes. | Outreach coordinator checks actual partner availability and referral needs. |

The shared planning page uses recorded demand by area and time. The application forecasts and staff review rules are separate. Original ensemble, workforce and road predictions are historical replays. The simplified priority estimator and care scenario model calculate predictions in the browser. The demo has no connection to dispatch, personnel or work-order systems. The potential buyer is a municipal operations/performance office, with department leads accountable for decisions.

## Evidence used in the poster

- 386,456 competition training calls (2022–24); 134,462 test calls (2025); 85,153 additional city calls (Jan–Aug 2026). The broader public call extract is used for planning.
- 90,346 test calls had recorded Priority 2. Earlier agency-assist calls differed by channel (81% P2 for 911 and 98% P3 for officer reports).
- Downtown / ASU had 13,761 multi-unit calls, 2,651 welfare checks, 740 public park calls and 17 severe crashes in 2025. Other areas have different service demands.
- Across eight areas in 2025, evenings (4 pm–midnight) had 11% fewer total calls, 15% more multi-unit calls, 27% more welfare checks and 45% more public park calls than days (8 am–4 pm). These are comparisons of counts, not causal effects or staffing estimates.
- Rio Salado Park recorded 147 of 190 nighttime public citizen-assistance calls between 10 pm and midnight. Verify the context before changing service hours.
- Ten forecast streets per quarter included 44 of 79 serious or fatal crashes in 2025; a crash-only count model also covered 44. Welfare-check forecasts identified one of the busiest shifts in 83 of 96 monthly area comparisons, tied with a historical average.
- City targets include police satisfaction (81% by 2028), traffic deaths (zero by 2035), park safety satisfaction (85% by 2029) and CARE 7 successful crisis engagement (95% quarterly). CARE 7 engagement is a separate outcome from welfare-check calls.

## Training and validation

The original priority ensemble uses two XGBoost configurations and CatBoost with historical feature engineering, class-frequency adjustment, component weights and class multipliers. Models use 2022–24 data for final fitting. The saved original configuration includes retrospectively selected decision settings, so its observed 2025 performance is unsuitable as an independent validation claim. The demo and poster emphasize historical explanation and planning results. The browser's simpler priority estimator uses type/channel/time counts, selects its adjustment on 2024 and refits on 2022–24.

Four planning forecasts were developed independently on records through 2024. Workforce uses boosted count trees with calendar variables and lagged daily counts. Park, road and care models use regularized Poisson regression with historical aggregates. Evaluation used subsequent 2025 periods and, when available, January–August 2026. Model performance gains over simple baselines are modest. The plan proposes a supervisor-reviewed 90-day pilot measuring actual service time, verified issues, repairs, referrals and outcomes. Actual resource savings and safety improvements require evaluation in the city.

## Package layout

- Poster PDF/PPTX and offline dashboard in the root.
- **Evidence/** contains aggregate area counts, shift counts, forecast comparisons, and feature-importance summaries. The geographic table uses published Tempe Character Areas and joins crash points to the matching geographic boundary. No individual identifiers are included.
- **Rebuild-demo/** contains the HTML template, aggregate snapshot, JavaScript builder and scenario tests. With Node.js 24 installed, run `node build_desk.cjs` then `node test_desk.cjs` in that folder. Open its generated CivicSignal.html.
- **Research-code/** contains core historical preparation, training and evaluation code. It requires the original Data4Camp tree, raw sources, original priority model artifacts and Python dependencies (pandas, NumPy, scipy, scikit-learn, joblib and Shapely 2). It is for research reproduction with those sources.

## References

- [City of Tempe Data Catalog](https://data.tempe.gov/)
- [Tempe Strategic Plan, November 2026](https://www.tempe.gov/home/showpublisheddocument/119654/639301639112600000), pages 5, 7–8.
- [2026 Community Survey](https://www.tempe.gov/home/showpublisheddocument/119646/639301630788100000), pages 46–48.
- [Data4Good 2026 competition and sponsors](https://www.datacamp.com/event/data4goodcompetition).


