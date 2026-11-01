# EDA findings

The dataset has 13,275,415 flights from January 2022 to December 2023. There are no missing values. We found 4 exact duplicate rows, so these should be removed before training.

Arrival delay is usually small or negative: the median is -6 minutes and the mean is 6.8 minutes. Using the 15-minute threshold, about 79.2% of flights are on time, 13.9% have a moderate delay, and 6.9% have a severe delay.

Delays are not evenly spread across the year. June and July are the worst months, with delay rates of about 24.8% and 25.4%. October and November are the best, at around 15%. Fridays also have a higher delay rate than most other days, at about 22.6%.

Departure time matters quite a bit. Early flights have the lowest delay rates: the 07:00–07:59 block is around 12.1%, while evening flights are much worse. The 19:00–19:59 block is around 28.4%, and the 21:00–21:59 block is around 28.1%.

The delay distribution has a long right tail. Most flights are close to schedule, but a small number have very large delays, with the maximum reaching 4,405 minutes. This is worth keeping in mind.

One data-quality detail also needs checking: `CRS_ELAPSED_TIME` contains a minimum value of -85 minutes, which is not physically meaningful. It may be an input error and should be investigated.

Airline performance varies a lot. Among airlines with at least 10,000 flights, delay rates range from about 14.7% for 9E to 31.1% for B6. F9 and G4 are also above 29%, while DL and YX are below 16%.

Origin airport also matters. Looking only at airports with at least 10,000 flights, the highest delay rates are at ASE (29.6%), PGD (28.4%), FLL (28.3%), and MCO (28.0%). Some smaller airports have much lower rates, but these comparisons should be treated carefully because airport traffic levels are different.
