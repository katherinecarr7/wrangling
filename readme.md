# Final Project: Analyzing the Length of Stay in Hospitals
Katherine

Introduction

The value of a hospital bed goes beyond what one may consider when they
contemplate hospital availability. Length of stay, abbreviated commonly
as LOS, can impact a hospital’s capacity and availability considerably
even if a patient’s stay is only lengthened by one day. What may seem as
just one more night to some patients, can often result in the horrors of
what is associated with the emergency room amongst other commonly
occurring issues such as the canceling of important procedures or
surgeries. For a past consulting project that I completed, a private
hospital requested that their LOS data be analyzed to see where they
could minimize costs within their budget to prevent them from going
under so this is a very relevant issue that is impacting healthcare
across the country.

Using a kaggle dataset that is comprised of a year of hospital data
within the four departments of this particular hospital which includes
the ICU, Emergency Room, General Care, and Surgery.

This dataset allows for the answers to questions I created around the
variables of the data set. Such as:

1.  What is the average patient length of stay, and is it dependent on
    patients or services?
2.  Do particular events or variables alter length of stay?
3.  Can an extended LOS be predicted upon a patient’s arrival?
4.  How many beds would be capable of a manageable patient capacity in
    which people are not turned away and how much would a reduced LOS
    impact this?

Data Cleaning Process

``` python
import pandas as pd
import numpy as np 
from sklearn.linear_model import LinearRegression, LogisticRegression
```

``` python
patients = pd.read_csv("~/Desktop/patients.csv")
weekly = pd.read_csv("~/Desktop/services_weekly.csv")
schedule = pd.read_csv("~/Desktop/staff_schedule.csv")

def clean_service(column): 
    return(column.str.replace('general_medicine', 'General Medicine')
                .str.replace('emergency', 'Emergency')
                .str.replace('surgery', 'Surgery'))

for table in [patients, weekly, schedule]:
    table['service'] = clean_service(table['service'])

services = ['Emergency', 'Surgery', 'General Medicine', 'ICU']
```

To prepare the data I used the pandas modules to read in the data from
each of the csv files and then corrected the information using the def
function to rename some of the columns. Additionally, I created a for
loop with the cleaned data and separated the services by creating a list
with the four categories.

To calculate length of stay, it is based on the number of days between
arrival and departure, by using the date range function within pandas.

``` python
patients['arrival_date'] = pd.to_datetime(patients['arrival_date'])
patients['departure_date'] = pd.to_datetime(patients['departure_date'])

patients['los'] = [len(pd.date_range(start=arrive, end=depart, freq='D')) -1 
for arrive, depart in zip(patients['arrival_date'], patients['departure_date'])]
```

The arrival and departure date columns were stored as text, so this
pandas function converts them to values that can be used to do the
arithmetic function for length of stay. Additionally, the zip function
is used to pair the arrival and departure dates and the for loop goes
over each of the values to create a length for each patient. This is
stored as a new column using the length function.

``` python
patients['long_stay'] = patients['los'] > 7 
patients['arrival_weekday'] = patients['arrival_date'].dt.day_name()

calendar = pd.DataFrame({'arrival_date': pd.date_range(start='2025-01-01', end='2025-12-31', freq='D')})
calendar['week'] = [min(day// 7 + 1, 52) for day in range(len(calendar))]
```

A new column under the name long_stay is created within my data to
identify whether or not the patient had a length of stay longer than 7
days, and once evaluated it shows up as true or false in my data frame.
Additionally, I created another column to assess which day of the week a
patient arrived and to assess whether or not a patient may stay longer
if they arrive on the weekend as an example.

I then created a new data frame with a row for each day of 2025 by
specifying the start and end dates and I then assigned each of the days
to a week of the year by going through each of the days by using a for
loop with a ceiling of 52 considering there are only 52 weeks in a year.

``` python
patients = pd.merge(left=patients, right=calendar, on='arrival_date', how='left')
patients[['service', 'arrival_date', 'los', 'week', 'long_stay']].head()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|     | service          | arrival_date | los | week | long_stay |
|-----|------------------|--------------|-----|------|-----------|
| 0   | Surgery          | 2025-03-16   | 6   | 11   | False     |
| 1   | Surgery          | 2025-12-13   | 1   | 50   | False     |
| 2   | General Medicine | 2025-06-29   | 6   | 26   | False     |
| 3   | Emergency        | 2025-10-12   | 11  | 41   | True      |
| 4   | ICU              | 2025-02-18   | 7   | 7    | False     |

</div>

To consolidate the data, I used a left-join between the calendar table
and the patients table on the key of arrival date, so that each patient
record is attributed to the arrival date or week number. Every patient
was kept with the left join and this was then previewed to ensure that
the merge worked properly.

## Question 1: How long is the average patient stay?

``` python
patients.groupby('los').size().reset_index(name='patients')
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|     | los | patients |
|-----|-----|----------|
| 0   | 1   | 76       |
| 1   | 2   | 66       |
| 2   | 3   | 68       |
| 3   | 4   | 72       |
| 4   | 5   | 68       |
| 5   | 6   | 82       |
| 6   | 7   | 77       |
| 7   | 8   | 75       |
| 8   | 9   | 79       |
| 9   | 10  | 75       |
| 10  | 11  | 63       |
| 11  | 12  | 67       |
| 12  | 13  | 70       |
| 13  | 14  | 62       |

</div>

To count each of the patient quantities for a particular length of stay,
I used a group by function on the length of stay column and I used the
size function for the number of rows with each length.

``` python
patients.groupby('service').agg({
    'los': ['count', 'mean', 'std', 'min', 'max'],
    'long_stay' : 'mean'
}).reset_index()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead tr th {
        text-align: left;
    }
</style>

<table class="dataframe" data-quarto-postprocess="true" data-border="1">
<thead>
<tr>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th">service</th>
<th colspan="5" data-quarto-table-cell-role="th"
data-halign="left">los</th>
<th data-quarto-table-cell-role="th">long_stay</th>
</tr>
<tr>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th">count</th>
<th data-quarto-table-cell-role="th">mean</th>
<th data-quarto-table-cell-role="th">std</th>
<th data-quarto-table-cell-role="th">min</th>
<th data-quarto-table-cell-role="th">max</th>
<th data-quarto-table-cell-role="th">mean</th>
</tr>
</thead>
<tbody>
<tr>
<td data-quarto-table-cell-role="th">0</td>
<td>Emergency</td>
<td>263</td>
<td>7.159696</td>
<td>3.815043</td>
<td>1</td>
<td>14</td>
<td>0.467681</td>
</tr>
<tr>
<td data-quarto-table-cell-role="th">1</td>
<td>General Medicine</td>
<td>242</td>
<td>6.995868</td>
<td>4.037683</td>
<td>1</td>
<td>14</td>
<td>0.450413</td>
</tr>
<tr>
<td data-quarto-table-cell-role="th">2</td>
<td>ICU</td>
<td>241</td>
<td>7.605809</td>
<td>4.049461</td>
<td>1</td>
<td>14</td>
<td>0.502075</td>
</tr>
<tr>
<td data-quarto-table-cell-role="th">3</td>
<td>Surgery</td>
<td>254</td>
<td>7.866142</td>
<td>3.885439</td>
<td>1</td>
<td>14</td>
<td>0.543307</td>
</tr>
</tbody>
</table>

</div>

For each hospital service, I wanted to summarize the length of stay
using the count, mean, std. dev., etc. Reset index was used in
particular for the service categories so that they were used as a column
and not an index.

By completing the aggregate pandas function, I have calculated that the
average stay for a patient is 7.4 days but the frequency of days ranging
from 1 to 14 are all common. Patients that are in the surgery unit
usually stay the longest at an average of 7.9 days with the shortest of
7.0 days for General Medicine. Stay length is about the same regardless
of the patient identity.

``` python
los_counts = patients.groupby('los').size()
losbar = los_counts.plot.bar(
    color='#4d9bef', rot=0, figsize = (8,8), xlabel = 'Length of stay in days', ylabel = 'Patients', title='Every stay length from 1 to 14 days is about equally common'
)
```

![](readme_files/figure-commonmark/cell-9-output-1.png)

I wanted to count the patients for each group within length of stay into
a series to be plotted which I then made into a bar chart. It displays
the conclusion that the patient counts are approximately the same for
all of the stay lengths indicating a nearly uniform distribution.

``` python
service_los = patients.groupby('service')['los'].mean()
service_spread = patients.groupby('service')['los'].std()

losbar2 = service_los.plot.barh(
    xerr = service_spread, color = 'palevioletred', figsize = (8,8), xlabel = 'Average length of stay in days', ylabel = '', title = 'Services are differentiated by under a day'
)
```

![](readme_files/figure-commonmark/cell-10-output-1.png)

I used the groupby function to calculate the average length of stay for
each of the services along with the standard deviation to then be used
in a horizontal bar chart for each of the bars representing a service
and the average stay with error bars. The average stays differ by less
than a day across services, and the wide error bars show that the
variation within each service is much bigger than the differences
between them.

## Question 2 Do the staffing and events with the hospital affect the length of stay?

``` python
staffing = schedule.pivot_table(index = ['week', 'service'], columns = 'role', values = 'present', aggfunc = 'mean').reset_index()
staffing.columns.name = None
```

I reshaped the staff schedule into a row per week and service for one
column representing each staff role. This then led to each cell holding
the mean of present for that combination. Since the present is a flag,
this will represent the share of scheduled staff in the role who were
present. I then used a pivot table to label the column header row with
the pivoted variable’s name.

``` python
attendance = schedule.groupby('week')['present'].mean().reset_index()
recorded_weeks = attendance[attendance['present'] > 0]['week']
print('Unrecorded weeks:', list(attendance[attendance['present'] ==0]['week']))
```

    Unrecorded weeks: [3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48, 51]

I used the groupby to calculate the average attendance rate for each
week, across all of the staff and services. By using reset index, I was
able to turn the result into a Dataframe and then only keep the weeks
where there was attendance recorded. I listed the weeks where attendance
is 0 and printed them to be excluded.

``` python
staffing = staffing[staffing['week'].isin(recorded_weeks)][['week','service','nurse']]
weekly = pd.merge(left=weekly, right=staffing, on=['week', 'service'], how='left')
weekly['refusal_rate'] = weekly['patients_refused']/weekly['patients_request']

weekly.groupby('event').agg({
    'patients_request' : 'mean',
    'refusal_rate': 'mean',
    'staff_morale': 'mean', 
    'nurse' : 'mean'
}).reset_index()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|     | event    | patients_request | refusal_rate | staff_morale | nurse    |
|-----|----------|------------------|--------------|--------------|----------|
| 0   | donation | 54.714286        | 0.389908     | 80.142857    | 0.851940 |
| 1   | flu      | 161.263158       | 0.657018     | 72.894737    | 0.873777 |
| 2   | none     | 56.201220        | 0.318877     | 73.146341    | 0.896872 |
| 3   | strike   | 40.545455        | 0.247537     | 53.727273    | 0.894481 |

</div>

I dropped the weeks without attendance and kept only the week, service,
and nurse columns. The nurse column is the nurses who were present which
was then left joined with the weekly service data by week and service to
keep every weekly row. This was used to compute the refusal rate which
compared the averages across event types to see how each of the events
relates to demand, refusla,s morale, and nurse attendance. Each column
is averaged per event.

``` python
patient_weeks = pd.merge(left=patients, 
                right=weekly[['week', 'service', 'event', 'staff_morale', 'nurse']], on = ['week', 'service'], how='left')
patient_weeks.groupby('event').agg({
    'los': ['count','mean'],
    'satisfaction' : 'mean'
}).reset_index()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead tr th {
        text-align: left;
    }
</style>

<table class="dataframe" data-quarto-postprocess="true" data-border="1">
<thead>
<tr>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th">event</th>
<th colspan="2" data-quarto-table-cell-role="th"
data-halign="left">los</th>
<th data-quarto-table-cell-role="th">satisfaction</th>
</tr>
<tr>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th">count</th>
<th data-quarto-table-cell-role="th">mean</th>
<th data-quarto-table-cell-role="th">mean</th>
</tr>
</thead>
<tbody>
<tr>
<td data-quarto-table-cell-role="th">0</td>
<td>donation</td>
<td>62</td>
<td>7.838710</td>
<td>79.677419</td>
</tr>
<tr>
<td data-quarto-table-cell-role="th">1</td>
<td>flu</td>
<td>100</td>
<td>6.960000</td>
<td>79.040000</td>
</tr>
<tr>
<td data-quarto-table-cell-role="th">2</td>
<td>none</td>
<td>784</td>
<td>7.436224</td>
<td>79.742347</td>
</tr>
<tr>
<td data-quarto-table-cell-role="th">3</td>
<td>strike</td>
<td>54</td>
<td>7.314815</td>
<td>78.425926</td>
</tr>
</tbody>
</table>

</div>

I attached the week context of the patient by joining on week and
service to give the event, staff morale, and nurse attendance for each
service and week they arrived to the hospital by keeping every patient
in a left join. I then compared patient outcomes across the type of
events with the number of patients, the average length of stay, and the
average satisfaction score to attempt to display if events result in
longer stays or lower satisfaction.

``` python
axes = pd.plotting.scatter_matrix(patient_weeks[['los','age','satisfaction', 'staff_morale', 'nurse']], figsize = (8,8))
```

![](readme_files/figure-commonmark/cell-15-output-1.png)

I then created code to draw a scatter plot of five numeric variables:
the length of stay, age, satisfaction, staff morale, and nurse
attendance. The matrix displayed that bad weeks change the quantity of
patients turned away, but they don’t change the length of stay
indicating that the problem lies in that there are too few beds and not
longer stays.

## Question 3: When a patient arrives, can we predict how long they will stay?

``` python
category_columns = []
for service in ['Surgery', 'General Medicine', 'ICU']:
    patient_weeks['service_' + service] = patient_weeks['service'] == service 
    category_columns.append('service_' + service)

for event in ['flu', 'strike', 'donation']:
    patient_weeks['event_' + event] = patient_weeks['event'] == event 
    category_columns.append('event_' + event)
```

I built a variable for the category columns to be used in the regression
model. I then created a true false column for service and used one
service without a column for a reference category to compare the other
services against. By leaving one out, I was able to avoid
multicollinearity. I then did the same thing for events with a for loop
without using the baseline so the event’s effect is measured against a
week with no event.

``` python
feature_sets = {
    'Age only' : ['age'],
    'Service only' : [c for c in category_columns if 'service_' in c],
    'Everything' : ['age', 'staff_morale'] + category_columns 
}
train = patient_weeks.iloc[0:750]
test = patient_weeks.iloc[750:1000]

model_results = pd.DataFrame({'features': list(feature_sets),
                            'test_accuracy': [None]* len(feature_sets)})                    
```

I created three sets of predictor columns to compare models with
different amounts of information. I then split the data by their row
position, with the first 750 rows training the model and the last 250
being used to test them. Lastly, I set up the results table into a
DataFrame with one row per feature set.

``` python
for name in feature_sets: 
    columns = feature_sets[name]
    model = LogisticRegression(solver='liblinear', random_state=1001)
    model.fit(train[columns], train['long_stay'])
    predicted_probs = model.predict_proba(test[columns])[:,1]
    model_results.loc[model_results['features'] == name, 'test_accuracy'] = \
        ((predicted_probs > 0.5) == test['long_stay']).mean()

print('Accuracy from always guessing the most common outcome:', max(test['long_stay'].mean(), 1-test['long_stay'].mean()))
model_results
```

    Accuracy from always guessing the most common outcome: 0.508

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|     | features     | test_accuracy |
|-----|--------------|---------------|
| 0   | Age only     | 0.504         |
| 1   | Service only | 0.528         |
| 2   | Everything   | 0.556         |

</div>

I started by creating a for loop to train and evaluate one logistic
regression model per feature set. I then created a logistic regression
model to predict a longer stay which has a yes or no outcome. I fit the
model on the training rows and then predicted the probability of a long
stay for each test patient which was then turned into a yes/no
prediction using a 0.5 cutoff. I compared this to the actual outcome and
recorded the fraction of correct predictions. Lastly, I printed the
baseline accuracy.

## Question 4: How many beds would be approximately needed for each service?

``` python
def simulate_year(beds, weekly_requests, average_stay): 
    all_weeks = list(weekly_requests.iloc[48:52]) + list(weekly_requests) 
    occupied, requested, admitted_total = 0,0,0

    for week_number in range(len(all_weeks)):
        for day in range(7):
            occupied -= np.sum(np.random.binomial(1,1/average_stay, occupied) == 1)
            arrivals = np.random.binomial(all_weeks[week_number], 1/7)
            admitted = min(arrivals, beds - occupied)
            occupied += admitted
            if week_number >= 4: 
                requested += arrivals
                admitted_total += admitted
    return 1 - admitted_total / requested
```

I then wanted to use a simulation to represent a year of daily
admissions for one ward with a fixed number of beds and return the share
of requested admissions that had to be refused. This was created by
integrating the last four weeks of the year with a warm up period and
then creating running totals. I then used for loops to represent the
discharges along with thearrivals, and to only admit as many arrivals as
the quatntity of free beds with an if statement to only count requests
and admissions after the 4 weeks. This was all used to calculate a final
refusal rate.

``` python
service_inputs = {}
for service in services: 
    service_inputs[service] = {
        'requests' : weekly[weekly['service'] == service]['patients_request'],
        'average_stay' : patients[patients['service'] == service]['los'].mean(),
        'current_beds': round(weekly[weekly['service'] == service]['available_beds'].mean())
    }
```

I created a dictionary to gather the inputs simulate_year needs for each
of the services. I then created a weekly admission request category, the
service’s average patient length of stay in days, and the service’s
typical bed count.

``` python
validation = pd.DataFrame({
    'service' : services, 
    'current_beds' : [service_inputs[s]['current_beds'] for s in services],
    'actual_refusal_rate' : [weekly[weekly['service'] == s]['patients_refused'].sum() / weekly[weekly['service'] == s]['patients_request'].sum() for s in services],
    'simulated_refusal_rate' : [
        pd.Series([simulate_year(service_inputs[s]['current_beds'], service_inputs[s]['requests'], service_inputs[s]['average_stay']) for _ in range(50)]).mean()
        for s in services
    ]
})
validation
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|     | service          | current_beds | actual_refusal_rate | simulated_refusal_rate |
|-----|------------------|--------------|---------------------|------------------------|
| 0   | Emergency        | 23           | 0.808655            | 0.811431               |
| 1   | Surgery          | 38           | 0.247657            | 0.286430               |
| 2   | General Medicine | 46           | 0.453864            | 0.461659               |
| 3   | ICU              | 15           | 0.178707            | 0.263957               |

</div>

I first started by checking that the simulation is realistic by
comparing its output with what actually happened. I built a table with
one row per service, and then created a bed count for service. Then I
created a refusal rate that was real for the year and a simulated rate
with the current bed count. I then showed the table which displays if
the simulated rates are close to the actual rates and then be a
guarantee of whether or not the simulation captures the real system
enough to trust its predictions for different bed counts.

``` python
def beds_needed(inputs, average_stay, target = 0.10, n_years=30):
    beds=5
    for step in [20,5,1]:
        refusal = 1
        while refusal > target: 
            beds += step 
            refusal = pd.Series([simulate_year(beds, inputs['requests'], average_stay)
            for _ in range(n_years)]).mean()
        beds -= step
    return beds + 1

scenarios = pd.DataFrame({
    'service' : [s for s in services for cut in [0, 1, 2]],
    'days_shorter' : [cut for s in services for cut in [0, 1, 2]],
    'beds_needed' : [None] * 12
})
```

I wanted to find the smallest number of beds to keep the refusal rate at
or below the target by testing the bed count. I used a for loop to do a
search through the data and to find an answer using less runs than
testing every bed count. This was then used to set up a scenario table
for each service with three lengths of stay, the current along with 1
and 2 days shorter. This showed how many fewer beds each service would
need if they could cut stays.

``` python
for service in services: 
    for cut in [0,1,2]: 
        inputs = service_inputs[service]
        scenarios.loc[(scenarios['service'] == service) & (scenarios['days_shorter'] == cut), 'beds_needed'] = beds_needed(inputs, inputs['average_stay'] -cut)

scenario_table = scenarios.pivot(index= 'service', columns='days_shorter', values='beds_needed').reset_index()
scenario_table.columns.name = None
scenario_table.columns = ['service', 'current_stays', 'one_day_shorter', 'two_days_shorter']
scenario_table = pd.merge(left=scenario_table, right=validation[['service', 'current_beds']], on = 'service', how = 'left')
scenario_table
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | service | current_stays | one_day_shorter | two_days_shorter | current_beds |
|----|----|----|----|----|----|
| 0 | Emergency | 157 | 136 | 116 | 23 |
| 1 | General Medicine | 118 | 101 | 86 | 46 |
| 2 | ICU | 23 | 20 | 17 | 15 |
| 3 | Surgery | 59 | 52 | 45 | 38 |

</div>

I then wanted to fill in the scenario table by using a for loop for each
service and the stay reduction to find the beds needed to keep refusals
at or below 10%. I then wrote the results into a matching row of
scenarios. I reshaped the data from long to wide and then removed the
header name to create new columns. To this table, I added each service’s
current bed count from the validation table and I displayed the final
table with the bed counts.

``` python
print('Beds today:' , scenario_table['current_beds'].sum())
print('Needed for 10% refusals:', scenario_table['current_stays'].sum())
print('...1 day shorter:', scenario_table['one_day_shorter'].sum())
print('...2 days shorter:', scenario_table['two_days_shorter'].sum())
```

    Beds today: 122
    Needed for 10% refusals: 357
    ...1 day shorter: 309
    ...2 days shorter: 264

I wanted to create a summary of all of the statistics created over my
code. I summed the total number of beds available today, the beds needed
to keep refusals at or below 10%, and the total beds needed if every
service cut its average stay by 1 and 2 days.

``` python
beds_chart = scenario_table[['service', 'current_beds', 'current_stays', 'one_day_shorter', 'two_days_shorter']]
beds_chart.columns = ['service', 'Beds today', 'Needed: current stays', 'Needed: 1 day shorter', 'Needed: 2 days shorter']

plotbeds = beds_chart.plot.bar(
    x = 'service', y = ['Beds today', 'Needed: current stays', 'Needed: 1 day shorter', 'Needed: 2 days shorter'], color=['#666666', '#1757ac', '#4d9bef', '#84b9f3'], rot = 0, figsize = (8,8), xlabel = '', ylabel = 'Beds', title = 'Beds today vs. beds needed to refuse 10% or fewer patients'
)
```

![](readme_files/figure-commonmark/cell-25-output-1.png)

I wanted to keep the service name, the current beds, and the beds-needed
scenarios, with renamed columns with labels. I then created a grouped
bar chart with one group of four bars for every service and the service
names under each of the groups. This allowed for me to see if each
service has too few or too many beds today, and how much shorter stays
would close the gap.

In order to keep bed refusals within the hospital at approximately 10%
or lower, it would take an amount of about 355 beds. Which is three
times the approximate 122 today. Instead of the current 33 beds within
the emergency unit, there would need to be 155 to 160. When patients are
sent home one day sooner, it frees approximately 45 beds. If it two
days, the amount is doubled to about 90. This would be the equivalent of
a new ward, but it still not enough to close the gap in needed beds for
Emergency.

Conclusions

Hospital stays are difficult to predict in that the information known at
arrival does not help us with understanding how and who will have an
extended stay at the hospital.

The pressure for capacity and care come from demand to stay in the
hospital rather than the current stays within the hospital. FOr example,
when there is an event such as the flu, it increases demand but it
doesn’t alter the stays within the hospital.

The emergency department of the hospital has the most extreme bed
deficit, they turn away approximately four out of five patients and in
order to lower their refusal rate to the optimal amount they would have
to have about seven times the current amount of beds.

An extra day in length of stay has a worth of about 45 beds, which is
why a faster discharge is targeted as a way to improve hospital
efficiency alongside an extended or expanded capacity within the
Emergency department.
