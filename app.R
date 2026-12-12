# Diabetes & Heart Disease Prediction - R Shiny App
# --------------------------------------------------
# Run in RStudio: open this file and click "Run App",
# or run: shiny::runApp()
# Deploy: click "Publish" in RStudio (shinyapps.io account needed),
# or see README.md for rsconnect steps.
#
# Model: Logistic Regression (glm, family = binomial)
# Data : data/diabetes.csv (Pima Indians Diabetes, Kaggle/UCI, 768 rows)
#        data/heart.csv    (Cleveland Heart Disease, Kaggle/UCI, 297 rows)
# NOTE : This is an educational risk-prediction demo.
#        It is NOT a medical diagnosis. Always consult a doctor.

library(shiny)

# ---------- Load & clean data ----------
diabetes <- read.csv("data/diabetes.csv")
for (col in c("Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI")) {
  diabetes[[col]][diabetes[[col]] == 0] <- NA
  diabetes[[col]][is.na(diabetes[[col]])] <- median(diabetes[[col]], na.rm = TRUE)
}
heart <- read.csv("data/heart.csv")

# ---------- Train models (simple & explainable) ----------
diabetes_model <- glm(Outcome ~ ., data = diabetes, family = binomial)
heart_model    <- glm(target ~ .,  data = heart,    family = binomial)

# Test accuracy with an 80/20 split (for display in the app)
set.seed(42)
idx <- sample(seq_len(nrow(diabetes)), 0.8 * nrow(diabetes))
m <- glm(Outcome ~ ., data = diabetes[idx, ], family = binomial)
p <- predict(m, diabetes[-idx, ], type = "response")
diabetes_acc <- mean(ifelse(p >= 0.5, 1, 0) == diabetes$Outcome[-idx])

set.seed(42)
idx <- sample(seq_len(nrow(heart)), 0.8 * nrow(heart))
m <- glm(target ~ ., data = heart[idx, ], family = binomial)
p <- predict(m, heart[-idx, ], type = "response")
heart_acc <- mean(ifelse(p >= 0.5, 1, 0) == heart$target[-idx])

risk_text <- function(prob) {
  pct <- round(prob * 100, 1)
  level <- if (prob < 0.30) "Low Risk" else if (prob < 0.60) "Moderate Risk" else "High Risk"
  list(pct = pct, level = level)
}

# ---------- User interface ----------
ui <- fluidPage(
  titlePanel("Diabetes & Heart Disease Prediction"),
  p("Enter the health information below and click Predict. ",
    "The model returns a risk percentage."),
  p(tags$b("Disclaimer: "),
    "Educational demo only - this is not a medical diagnosis. ",
    "For any health concern, please consult a doctor."),

  tabsetPanel(
    tabPanel("Diabetes Prediction",
      sidebarLayout(
        sidebarPanel(
          numericInput("d_preg", "Pregnancies", 2, min = 0, max = 20),
          numericInput("d_glucose", "Glucose (mg/dL)", 140, min = 0, max = 300),
          numericInput("d_bp", "Blood Pressure (mm Hg)", 80, min = 0, max = 200),
          numericInput("d_skin", "Skin Thickness (mm)", 25, min = 0, max = 100),
          numericInput("d_insulin", "Insulin (mu U/ml)", 100, min = 0, max = 900),
          numericInput("d_bmi", "BMI", 32, min = 0, max = 70, step = 0.1),
          numericInput("d_dpf", "Diabetes Pedigree Function", 0.5,
                       min = 0, max = 3, step = 0.01),
          numericInput("d_age", "Age (years)", 45, min = 1, max = 120),
          actionButton("d_predict", "Predict Diabetes Risk",
                       class = "btn-primary")
        ),
        mainPanel(
          h3("Result"),
          verbatimTextOutput("d_result"),
          plotOutput("d_plot", height = "180px"),
          p(sprintf("Model: Logistic Regression | Dataset: 768 patients | Test accuracy: %.1f%%",
                    diabetes_acc * 100))
        )
      )
    ),

    tabPanel("Heart Disease Prediction",
      sidebarLayout(
        sidebarPanel(
          numericInput("h_age", "Age (years)", 55, min = 1, max = 120),
          selectInput("h_sex", "Sex",
                      choices = c("Female" = 0, "Male" = 1), selected = 1),
          selectInput("h_cp", "Chest Pain Type",
                      choices = c("Typical angina" = 1, "Atypical angina" = 2,
                                  "Non-anginal pain" = 3, "Asymptomatic" = 4),
                      selected = 4),
          numericInput("h_trestbps", "Resting Blood Pressure (mm Hg)", 140,
                       min = 50, max = 250),
          numericInput("h_chol", "Cholesterol (mg/dL)", 260, min = 0, max = 600),
          selectInput("h_fbs", "Fasting Blood Sugar > 120 mg/dL",
                      choices = c("No" = 0, "Yes" = 1), selected = 0),
          selectInput("h_restecg", "Resting ECG",
                      choices = c("Normal" = 0, "ST-T abnormality" = 1,
                                  "Left ventricular hypertrophy" = 2),
                      selected = 2),
          numericInput("h_thalach", "Max Heart Rate Achieved", 130,
                       min = 50, max = 250),
          selectInput("h_exang", "Exercise Induced Angina",
                      choices = c("No" = 0, "Yes" = 1), selected = 1),
          numericInput("h_oldpeak", "ST Depression (oldpeak)", 1.5,
                       min = 0, max = 10, step = 0.1),
          selectInput("h_slope", "Slope of Peak Exercise ST Segment",
                      choices = c("Upsloping" = 1, "Flat" = 2,
                                  "Downsloping" = 3), selected = 2),
          numericInput("h_ca", "Major Vessels Colored by Fluoroscopy (0-3)",
                       1, min = 0, max = 3),
          selectInput("h_thal", "Thalassemia",
                      choices = c("Normal" = 3, "Fixed defect" = 6,
                                  "Reversible defect" = 7), selected = 7),
          actionButton("h_predict", "Predict Heart Disease Risk",
                       class = "btn-primary")
        ),
        mainPanel(
          h3("Result"),
          verbatimTextOutput("h_result"),
          plotOutput("h_plot", height = "180px"),
          p(sprintf("Model: Logistic Regression | Dataset: 297 patients | Test accuracy: %.1f%%",
                    heart_acc * 100))
        )
      )
    )
  )
)

# ---------- Server logic ----------
server <- function(input, output) {

  d_prob <- eventReactive(input$d_predict, {
    new_data <- data.frame(
      Pregnancies = input$d_preg, Glucose = input$d_glucose,
      BloodPressure = input$d_bp, SkinThickness = input$d_skin,
      Insulin = input$d_insulin, BMI = input$d_bmi,
      DiabetesPedigreeFunction = input$d_dpf, Age = input$d_age
    )
    as.numeric(predict(diabetes_model, new_data, type = "response"))
  })

  output$d_result <- renderText({
    r <- risk_text(d_prob())
    sprintf("Diabetes Risk: %.1f%%\nRisk Level: %s", r$pct, r$level)
  })

  output$d_plot <- renderPlot({
    pct <- d_prob() * 100
    barplot(pct, ylim = c(0, 100), col = "#1a7f5a",
            main = "Diabetes Risk (%)", ylab = "Risk %")
    abline(h = c(30, 60), lty = 2, col = "red")
  })

  h_prob <- eventReactive(input$h_predict, {
    new_data <- data.frame(
      age = input$h_age, sex = as.numeric(input$h_sex),
      cp = as.numeric(input$h_cp), trestbps = input$h_trestbps,
      chol = input$h_chol, fbs = as.numeric(input$h_fbs),
      restecg = as.numeric(input$h_restecg), thalach = input$h_thalach,
      exang = as.numeric(input$h_exang), oldpeak = input$h_oldpeak,
      slope = as.numeric(input$h_slope), ca = input$h_ca,
      thal = as.numeric(input$h_thal)
    )
    as.numeric(predict(heart_model, new_data, type = "response"))
  })

  output$h_result <- renderText({
    r <- risk_text(h_prob())
    sprintf("Heart Disease Risk: %.1f%%\nRisk Level: %s", r$pct, r$level)
  })

  output$h_plot <- renderPlot({
    pct <- h_prob() * 100
    barplot(pct, ylim = c(0, 100), col = "#b03a2e",
            main = "Heart Disease Risk (%)", ylab = "Risk %")
    abline(h = c(30, 60), lty = 2, col = "red")
  })
}

shinyApp(ui = ui, server = server)
