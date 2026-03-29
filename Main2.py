#create a ml program that will classify 4 diff types of flowers from the data set
#impornt the necessary libraries we will use for this program
#for our ml we are importing our toy data set from our sklearn library

from sklearn import datasets

#now we are importing from sklearn our training and testing libraies

from sklearn.model_selection import train_test_split

#we could use many different  ml algorithms, but the easyist to understand is the descision tree

from sklearn.tree import DecisionTreeClassifier

# we need sklearns acuracy score to grade how our model is doing during testing.

from sklearn.metrics import accuracy_score
print("=" * 60)
print("\t*** Welcome to the Flower Classification Program! ***")
print("""
This program uses a machine learning model to classify different types
of flowers based on their measurements. The model will be trained on
data and then tested to evaluate how accurate it is.
""")
print("=" * 60)



#####lets load the data set iris###

iris = datasets.load_iris()

#now lets stuff the dataset into x and y variables-rows and columns
#x here is the data features that describe the flowers and y is the answer.

X = iris.data
y = iris.target

#lets use flower names for humans to understand the output better where a machine would give us 0,1,2

flower_names = iris.target_names

#########Explore the data#####
#make this easy to understand for us as ML engineers and our users
#print out a header

print("\n\n")
print("=" *50)
print("IRIS DATASET - FLOWER CLASSIFICATION using MACHINE LEARNING")
print ("=" *50)
print("\n\n")

#our data is in a table like excel

print(f"\tTotal number of flowers in the dataset: {X.shape[0]}")

#our features in this case are the measurements of the flowers,
#so we have 4 feautures for each flower

print(f"Number of features describing each flower: {X.shape[1]}")
print(f"\tThe 4 measurements (features) are: ")
for each_feature in iris.feature_names:
    print(f"\t\t{each_feature}")

    #next these are the three types of flowers we are trying to classify

    print(f"\tThe 3 types of flower (tarhet classes) are:")
    for each_flower in flower_names:
        print(f"\t\t- {each_flower.capitalize()}")

        print("\n\n")


     #print out the first 5 rows of our data to see what it looks like
    print(f"\t*** Here are the First 5 rows of the data:***")  
    print("=" *50)

    for i in range(5):
        print(f"\tFlower #{i + 1}: ")
        #column o is the sepal length
        print(f"\t\tSepal Length: {X[i][0]} cm")
        #column 1 is the sepal width
        print(f"\t\tSepal Width: {X[i][1]} cm")
        #column 2 is the petal length
        print(f"\t\tPetal Length: {X[i][2]} cm")
        #column 3 is the petal width
        print(f"\t\tPetal Width: {X[i][3]} cm")
        print(f"\t\tThis flower is a: {flower_names[y[i]].capitalize()}")
        print("\n\n")


        ###Step 4 - split the datas into training and testing sets
#we will use 80% of the data for training and 20% for testing
#80/20 is a common split in ML but be very open to trying different splits like 70/30 or 90/10
#like 70/30 or 90/10


#remeber x is the data features and y is the target classes
# x = the measurements of the flowers which can also be called the input data
#y = the type of flower which can also be called the output data or target classes
#our test size is 0.2 which means 20% of the data will be used for testing and 80% for training
#random state this will be random at first but will repeat the same split everytime you run the program
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#now lets let our user know whats going on
print("\n\n")
print("\t*** Splitting the data into training and testing sets... ***")
print(f"\t\tNumber of flowers in the training (studying) set: {len(X_train)}")
print(f"\t\tNumber of flowers in the testing (Quiz the model) set: {len(X_test)}")
print("\n\n")

######step 5 - create the machine learning model#####
#here we are creating the AI brain of our program,which is the decision tree classifier
#this is the algorithm that will learn from the training data and make predictions on the testing data
#at this point our model knows nothing, just like a student on day one but we will give it data
#think of this model like a student

model = DecisionTreeClassifier(max_depth=3, random_state=42)

#max depth is 3 which means tree will have a max of 3 levels
#this is a way to prevent overfitting,which is basically memorizing the training datat instead of
#learning from it, which is what we want our model to do and can lead to poor performance
#right now just remeber max depth is a tool you can use in the future to prevent overfitting

print("\t*** we have created the model,but before training it, it has no knowledge: ***")

############ step 6 train the model ########
#we will train the model using the fit method. it is us teaching the ai brain our ai student
#remeber this is the training phas not testing phase

#lets feed the training data x train and the correct answers y train to the model so it can learn from it
print("\n\n")
print("\t*** Now we will train the model using the training data: ***")
model.fit(X_train, y_train)
print("\t*** the model has now learned from the training data and is ready to made predicitions on the testing data: ***")


############step 7 test the model ###
#this is the quiz for our ai student to see how well it does
print("\n\n")
print("\t*** Now we will test the model by Quizzing our AI student using the testing data: ***")
predictions = model.predict(X_test)
print("\t*** The model has made its predictions on the testing data: ***")
print("\n\n")

####step 8 evaluate the model ###
#basically grading our Ai student
#we will grade our Ai student
print("\t*** Now we will evaluate the AI student model performance using the accuracy score: ***")
accuracy_score = accuracy_score(y_test, predictions)
print(f"\t*** The model's accuracy on the testing data is: {accuracy_score * 100:.1f}% ***")
num_correct = sum(predictions == y_test)
num_total = len(y_test)
print(f"\t*** The model got {num_correct} out of {num_total} correct on the testing data.***")
print("\n\n")

#################step 9 show the results of the predictions
# here is the proof of how our AI student did on the quiz
print("\t*** Detailed results by our AI student on the testing data: ***")
print("=" *50)
for i, (predicted,actual) in enumerate(zip(predictions, y_test)):
    # convert the predicted and actual class labels from numbers to flower names for better understanding
    predicted_name = flower_names[predicted].capitalize()
    actual_name = flower_names[actual].capitalize()

    #now we can check if our AI student got the prediction right or wrong
    if predicted == actual:
        #our AI student got it right
        result = "Correct"
    else:
        #our AI student got it wrong
        result = "Incorrect"
        #print out the details of each prediction
        print(f"\tFlower #{i + 1}: Predicted: {predicted_name}, Actual: {actual_name} - {result}")
        print("\n\n")
        print("=" *50)
        print("\n\n")
print("\n" + "=" * 60)
print("*** Now it's your turn to test the model! ***")
print("Enter flower measurements below:")

try:
    # Ask user for ALL 4 required inputs
    sepal_length = float(input("Enter sepal length (cm): "))
    sepal_width = float(input("Enter sepal width (cm): "))
    petal_length = float(input("Enter petal length (cm): "))
    petal_width = float(input("Enter petal width (cm): "))
    #ask users for all requied inputs and convert them to float numbers

    # Put inputs into the correct format (2D list)
    user_flower = [[sepal_length, sepal_width, petal_length, petal_width]]

    # Use the trained model to predict the flower type based on user input
    prediction = model.predict(user_flower)

    # Convert prediction to readable flower name
    predicted_name = flower_names[prediction[0]].capitalize()

    print("\nPrediction Result:")
    print(f"This flower is most likely: {predicted_name}")

except:
    print("Invalid input. Please enter numbers only.")
    #with this the program catches the error if the user enters something that is not a number and gives them a message instead of crashing the program.

         











  
