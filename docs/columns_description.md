# Dataset - column description

| Column                | Description                                                                    |
| --------------------- | ------------------------------------------------------------------------------ |
| YEAR                  | Year of the flight.                                                            |
| QUARTER               | Quarter of the year (1-4).                                                     |
| MONTH                 | Month of the year (1-12).                                                      |
| DAY_OF_MONTH          | Day of the month (1-31).                                                       |
| DAY_OF_WEEK           | Day of the week (1 = Monday, 7 = Sunday).                                      |
| FL_DATE               | Flight date.                                                                   |
| OP_UNIQUE_CARRIER     | Airline code (e.g. AA, DL).                                                    |
| OP_CARRIER_AIRLINE_ID | Numeric ID of the airline.                                                     |
| OP_CARRIER            | Airline code, same as OP_UNIQUE_CARRIER here.                                  |
| TAIL_NUM              | Aircraft registration number.                                                  |
| OP_CARRIER_FL_NUM     | Flight number.                                                                 |
| ORIGIN_AIRPORT_ID     | Numeric ID of the origin airport.                                              |
| ORIGIN_AIRPORT_SEQ_ID | Numeric ID of the origin airport, versioned over time.                         |
| ORIGIN_CITY_MARKET_ID | Numeric ID of the origin city market (cities with several airports share one). |
| ORIGIN                | Origin airport code (e.g. JFK).                                                |
| ORIGIN_CITY_NAME      | Origin city and state name.                                                    |
| ORIGIN_STATE_ABR      | Origin state abbreviation.                                                     |
| ORIGIN_STATE_FIPS     | Origin state numeric FIPS code.                                                |
| ORIGIN_STATE_NM       | Origin state full name.                                                        |
| ORIGIN_WAC            | Origin World Area Code (numeric region ID).                                    |
| DEST_AIRPORT_ID       | Numeric ID of the destination airport.                                         |
| DEST_AIRPORT_SEQ_ID   | Numeric ID of the destination airport, versioned over time.                    |
| DEST_CITY_MARKET_ID   | Numeric ID of the destination city market.                                     |
| DEST                  | Destination airport code.                                                      |
| DEST_CITY_NAME        | Destination city and state name.                                               |
| DEST_STATE_ABR        | Destination state abbreviation.                                                |
| DEST_STATE_FIPS       | Destination state numeric FIPS code.                                           |
| DEST_STATE_NM         | Destination state full name.                                                   |
| DEST_WAC              | Destination World Area Code.                                                   |
| CRS_DEP_TIME          | Scheduled departure time.                                                      |
| DEP_TIME_BLK          | Scheduled departure hour block (e.g. 1800-1859).                               |
| CRS_ARR_TIME          | Scheduled arrival time.                                                        |
| ARR_TIME_BLK          | Scheduled arrival hour block.                                                  |
| CRS_ELAPSED_TIME      | Scheduled flight duration, in minutes.                                         |
| DISTANCE              | Distance between origin and destination, in miles.                             |
| DISTANCE_GROUP        | Distance bucket in 250-mile intervals.                                         |
