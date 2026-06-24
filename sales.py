import pandas as pd
import numpy as np

import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error

from statsmodels.tsa.arima.model import ARIMA

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

df = pd.read_csv("sales.csv")

df["date"] = pd.to_datetime(df["date"])

df.set_index(
    "date",
    inplace=True
)


print(df.head())

plt.plot(df["sales"])

plt.title("Sales Trend")

plt.xlabel("Date")
plt.ylabel("Sales")

plt.show()


train_size = int(len(df)*0.8)

train = df[:train_size]

test = df[train_size:]


model = ARIMA(
    train["sales"],
    order=(5,1,2)
)


arima_model = model.fit()


print(arima_model.summary())


forecast = arima_model.forecast(
    steps=len(test)
)


plt.plot(test["sales"], label="Actual")

plt.plot(
    forecast,
    label="ARIMA Prediction"
)


plt.legend()

plt.show()

scaler = MinMaxScaler()


scaled_data = scaler.fit_transform(
    df[["sales"]]
)

def create_dataset(data, time_step=3):

    X=[]
    y=[]


    for i in range(len(data)-time_step):

        X.append(
            data[i:i+time_step]
        )

        y.append(
            data[i+time_step]
        )


    return np.array(X), np.array(y)



X,y = create_dataset(
    scaled_data
)


split = int(len(X)*0.8)


X_train = X[:split]

X_test = X[split:]


y_train = y[:split]

y_test = y[split:]


model = Sequential()


model.add(
    LSTM(
        50,
        return_sequences=True,
        input_shape=(3,1)
    )
)


model.add(
    LSTM(50)
)


model.add(
    Dense(1)
)


model.compile(
    optimizer="adam",
    loss="mse"
)


model.summary()


model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=8
)

prediction = model.predict(
    X_test
)


prediction = scaler.inverse_transform(
    prediction
)


actual = scaler.inverse_transform(
    y_test
)

plt.plot(
    actual,
    label="Actual Sales"
)


plt.plot(
    prediction,
    label="LSTM Prediction"
)


plt.legend()

plt.show()