### 1 
discarded the authors 512 features because they were standardized (-1,1 0 mean) and included test and train data which would have immediately caused a leak

windows overlap by 50%, which allowed us to reconstruct a timeline from the data that had no time using Hz

Fig. 1b is important - it shows that every participant performed all six activities and contributed a similar number of windows, allowing us to split the data by subject rather than chronologically.

fig 2 predicts that we are gonna have trouble differentiating between the static and non static movements themselves.

fig 3 shows that every subject follows a protocal

### 2

better generilization for a non chronological split

Lookback L = 128 samples = 2.56 s, horizon h = 0, hop 64.

128 samples ÷ 50 samples/s = 2.56 s --> runs a 50Hz

### 3

used hand-crafted features to have better baseline

Majority class - What does “doing nothing” score? (the floor)

Logistic regression on features - Can a linear model on sensible features do it?

Random forest on features - Can a non-linear model on sensible features do it?

regularisation beats capacity across subjects. simplicity helps better generalize for new people

### 4
cross entropy punishes confident mistakes harder
- no class weights because are classes are very balanced

we had 60 epochs allowemnet but our model only used 12 

used multiple seeds to ensure results are accurate, not lucky

protocal does not force an equilization because it wouldn't be fair for CNN and MLP. penalizing for converging slower doesnt have much benifit

### 5

MLP flattens destroying temporal advantage - every offset it must relearn the pattern. CNN learns it once

because there is so many parameters the model takes the path of least resistance and begins memorizing the training

- reference MLP has two hidden layers of 256 and 128 with no dropout
- The tuned one from the grid is a single 256-unit hidden layer with dropout 
0.5

The smallest architecture won. Single hidden layer, 297k params, beating the 723k two-layer version. More capacity didn’t help — same lesson as C=0.01 winning for logistic regression.

The winner uses the heaviest dropout (0.5) and the lower learning rate. Everything points toward regularisation when generalising across people.

it also computes fast because its just a large matrix multiplication unlike the other models 

Step	What happens	Shape
Input	        One clip: 9 signals × 128 time steps	9 × 128
Flatten	            Unroll into one long list	1,152 numbers
Hidden layer (Linear)	    256 neurons, each a weighted sum of all 1,152 inputs plus a bias	256
ReLU	        Keeps positives, zeroes out negatives	256
Dropout (0.5)	    During training only, randomly switches off half the neurons	        256
Output layer (Linear)	6 neurons, one per activity	6
Softmax (at prediction)	    Turns the 6 scores into probabilities that sum to 1	6

val_accuracy --> how many did model label correct out of total 
val_macro_f1 --> averaged F1 per activity 
- Precision: how often am I right
- Recall:  how many did I actually find 

### 6

	    	        params      val macro-F1
MLP (no dropout)	328,838	    0.874
CNN (default)	    62,342	    0.914

Winner: filters=64, kernel=9, blocks=3, lr=1e-3

kernel=5 is too short to capture walking pattern

CNN is better and smaller

### 7

CNN did not beat LogReg but They’re statistically tied — the subject-level bootstrap interval spans zero. The entire deficit is SITTING and STANDING, which are separated by a static gravity tilt that logistic regression receives as an explicit feature while the CNN has to infer it through pattern-detection layers. The CNN is strictly better on the periodic classes — zero errors on downstairs. And with only 16 training subjects, 80k parameters overfit individual hip geometry, which is why the most regularised baseline configuration won.

The sit stand pair produce the most amount of errors because they are both motionless.