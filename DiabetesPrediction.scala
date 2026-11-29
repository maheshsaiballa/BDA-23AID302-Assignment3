// =====================================================================
// Assignment 3 : Machine Learning Pipeline using Spark MLlib
// Title        : Healthcare Disease Prediction Using Apache Spark MLlib
// Dataset      : Pima Indians Diabetes Dataset (768 rows, 8 features + Outcome)
// Subject      : Big Data Analytics (23AID302)
// =====================================================================

import org.apache.spark.ml.{Pipeline, PipelineModel, PipelineStage}
import org.apache.spark.ml.classification.{DecisionTreeClassifier, LogisticRegression, RandomForestClassifier}
import org.apache.spark.ml.evaluation.{BinaryClassificationEvaluator, MulticlassClassificationEvaluator}
import org.apache.spark.ml.feature.{Imputer, StandardScaler, VectorAssembler}
import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.functions._
import java.nio.file.Files
import scala.io.StdIn

object DiabetesPrediction {

  def line(title: String): Unit =
    println(s"\n${"=" * 75}\n $title\n${"=" * 75}")

  val featureCols: Array[String] = Array("Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age")
  val labelCol = "Outcome"

  // In this dataset a value of 0 is medically impossible for these columns -> it means "missing"
  val zeroMeansMissing: Array[String] = Array("Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI")

  def main(args: Array[String]): Unit = {

    val dataPath =
      if (args.nonEmpty) args(0)
      else if (Files.exists(java.nio.file.Paths.get("diabetes.csv"))) "diabetes.csv"
      else "data/diabetes.csv"

    val spark = SparkSession.builder()
      .appName("Diabetes Prediction - Spark MLlib")
      .master("local[*]")
      .config("spark.sql.shuffle.partitions", "4")
      .getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    import spark.implicits._

    // ------------------------------------------------------------------
    // Task 2 : Load the dataset into a DataFrame
    // (works with the Kaggle file WITH header, or the UCI/GitHub file WITHOUT header)
    // ------------------------------------------------------------------
    val firstTry = spark.read.option("header", "true").option("inferSchema", "true").csv(dataPath)
    val loaded =
      if (firstTry.columns.contains(labelCol)) firstTry
      else spark.read.option("header", "false").option("inferSchema", "true").csv(dataPath)
             .toDF(featureCols :+ labelCol: _*)

    // all columns -> Double (required by Imputer / MLlib)
    val rawDF = loaded.select((featureCols :+ labelCol).map(c => col(c).cast("double").alias(c)): _*).cache()

    line("2. DATASET LOADED")
    rawDF.printSchema()
    println(s"Rows = ${rawDF.count()}, Columns = ${rawDF.columns.length}")
    rawDF.show(5)
    rawDF.describe(featureCols: _*).show()

    // ------------------------------------------------------------------
    // Task 3 : Pre-processing
    // ------------------------------------------------------------------
    line("3a. MISSING / INVALID VALUES")
    println("Null values per column:")
    rawDF.select(rawDF.columns.map(c => sum(when(col(c).isNull, 1).otherwise(0)).alias(c)): _*).show()
    println("Zero values per column (0 is INVALID for Glucose, BloodPressure, SkinThickness, Insulin, BMI):")
    rawDF.select(rawDF.columns.map(c => sum(when(col(c) === 0, 1).otherwise(0)).alias(c)): _*).show()

    line("3b. HANDLING MISSING VALUES")
    // Step 1: convert invalid zeros to null
    val withNulls = zeroMeansMissing.foldLeft(rawDF) { (df, c) =>
      df.withColumn(c, when(col(c) === 0, lit(null).cast("double")).otherwise(col(c)))
    }
    // Rows with a missing label cannot be used for training
    val cleanDF = withNulls.na.drop(Seq(labelCol)).cache()
    println("After converting invalid zeros to null:")
    cleanDF.select(cleanDF.columns.map(c => sum(when(col(c).isNull, 1).otherwise(0)).alias(c)): _*).show()
    println("These nulls are filled with the column MEDIAN using MLlib Imputer (inside the pipeline).")

    line("3c. FEATURES AND TARGET CLASS")
    println(s"Input features (${featureCols.length}) : ${featureCols.mkString(", ")}")
    println(s"Target class          : $labelCol  (1 = diabetic, 0 = non-diabetic)")
    println("Class distribution:")
    cleanDF.groupBy(labelCol).count().orderBy(labelCol).show()

    // ------------------------------------------------------------------
    // Task 4 : Pipeline stages (Imputer -> VectorAssembler -> StandardScaler -> Model)
    // ------------------------------------------------------------------
    val imputedCols = featureCols.map(_ + "_imp")
    val imputer = new Imputer()
      .setInputCols(featureCols).setOutputCols(imputedCols).setStrategy("median")
    val assembler = new VectorAssembler()
      .setInputCols(imputedCols).setOutputCol("rawFeatures")
    val scaler = new StandardScaler()
      .setInputCol("rawFeatures").setOutputCol("features").setWithMean(true).setWithStd(true)

    line("3d. CONVERSION TO SPARK MLlib FORMAT (label + features vector)")
    val prepModel = new Pipeline().setStages(Array(imputer, assembler, scaler)).fit(cleanDF)
    prepModel.transform(cleanDF).select(col(labelCol).alias("label"), col("features")).show(5, truncate = false)

    // ------------------------------------------------------------------
    // Task 6 : Train / test split
    // ------------------------------------------------------------------
    line("6. TRAIN / TEST SPLIT (80 : 20)")
    val Array(trainDF, testDF) = cleanDF.randomSplit(Array(0.8, 0.2), seed = 42)
    trainDF.cache(); testDF.cache()
    println(s"Training rows = ${trainDF.count()}, Testing rows = ${testDF.count()}")

    // ------------------------------------------------------------------
    // Task 5 & 7 : Three classifiers, each in its own full pipeline
    // ------------------------------------------------------------------
    val lr = new LogisticRegression()
      .setLabelCol(labelCol).setFeaturesCol("features").setMaxIter(100).setRegParam(0.01)
    val dt = new DecisionTreeClassifier()
      .setLabelCol(labelCol).setFeaturesCol("features").setMaxDepth(5).setSeed(42)
    val rf = new RandomForestClassifier()
      .setLabelCol(labelCol).setFeaturesCol("features").setNumTrees(100).setMaxDepth(8).setSeed(42)

    val models: Seq[(String, PipelineStage)] = Seq(
      "Logistic Regression" -> lr, "Decision Tree" -> dt, "Random Forest" -> rf)

    def metric(name: String, pred: DataFrame, label: Double = -1): Double = {
      val e = new MulticlassClassificationEvaluator()
        .setLabelCol(labelCol).setPredictionCol("prediction").setMetricName(name)
      if (label >= 0) e.setMetricLabel(label)
      e.evaluate(pred)
    }
    val aucEval = new BinaryClassificationEvaluator()
      .setLabelCol(labelCol).setRawPredictionCol("rawPrediction").setMetricName("areaUnderROC")

    case class Result(model: String, accuracy: Double, precision: Double, recall: Double,
                      f1: Double, auc: Double, fitted: PipelineModel)

    val results = models.map { case (name, clf) =>
      line(s"7. TRAINING & EVALUATING : $name")
      val pipeline = new Pipeline().setStages(Array(imputer, assembler, scaler, clf))
      val t0 = System.nanoTime()
      val fitted = pipeline.fit(trainDF)
      println(f"Training time: ${(System.nanoTime() - t0) / 1e9}%.2f s")
      val pred = fitted.transform(testDF).cache()

      println("Sample predictions:")
      pred.select(col(labelCol), col("prediction"), col("probability")).show(5, truncate = false)
      println("Confusion matrix (rows = actual, columns = predicted):")
      pred.groupBy(labelCol).pivot("prediction", Seq(0.0, 1.0)).count().na.fill(0).orderBy(labelCol).show()

      // Precision / Recall / F1 are reported for the POSITIVE class (diabetic = 1),
      // which is what matters in disease screening.
      val r = Result(name,
        metric("accuracy", pred),
        metric("precisionByLabel", pred, 1.0),
        metric("recallByLabel", pred, 1.0),
        metric("fMeasureByLabel", pred, 1.0),
        aucEval.evaluate(pred), fitted)
      println(f"Accuracy=${r.accuracy}%.4f  Precision=${r.precision}%.4f  Recall=${r.recall}%.4f  F1=${r.f1}%.4f  AUC=${r.auc}%.4f")
      println(f"(weighted) Precision=${metric("weightedPrecision", pred)}%.4f  Recall=${metric("weightedRecall", pred)}%.4f  F1=${metric("f1", pred)}%.4f")
      r
    }

    // ------------------------------------------------------------------
    // Task 8 : Performance comparison table
    // ------------------------------------------------------------------
    line("8. PERFORMANCE COMPARISON (positive class = diabetic)")
    results.map(r => (r.model, r.accuracy, r.precision, r.recall, r.f1, r.auc))
      .toDF("Model", "Accuracy", "Precision", "Recall", "F1_Score", "AUC_ROC")
      .select(col("Model") +: Seq("Accuracy", "Precision", "Recall", "F1_Score", "AUC_ROC").map(c => round(col(c), 4).alias(c)): _*)
      .show(truncate = false)

    // ------------------------------------------------------------------
    // Task 9 : Best model (highest F1, tie-break on accuracy)
    // ------------------------------------------------------------------
    line("9. BEST-PERFORMING MODEL")
    val best = results.maxBy(r => (r.f1, r.accuracy))
    println(f"Best model = ${best.model}  (F1 = ${best.f1}%.4f, Accuracy = ${best.accuracy}%.4f)")
    println("F1-score is used because the classes are imbalanced (~35% diabetic) and it balances")
    println("precision (few false alarms) and recall (few missed diabetic patients).")

    best.fitted.stages.last match {
      case m: org.apache.spark.ml.classification.RandomForestClassificationModel =>
        println("Feature importances:")
        featureCols.zip(m.featureImportances.toArray).sortBy(-_._2).foreach { case (f, v) => println(f"  $f%-26s $v%.4f") }
      case m: org.apache.spark.ml.classification.DecisionTreeClassificationModel =>
        println("Feature importances:")
        featureCols.zip(m.featureImportances.toArray).sortBy(-_._2).foreach { case (f, v) => println(f"  $f%-26s $v%.4f") }
      case m: org.apache.spark.ml.classification.LogisticRegressionModel =>
        println("Coefficients (on standardised features):")
        featureCols.zip(m.coefficients.toArray).sortBy(x => -math.abs(x._2)).foreach { case (f, v) => println(f"  $f%-26s $v%.4f") }
      case _ =>
    }

    // ------------------------------------------------------------------
    // Task 10 : Predict new patient records
    // ------------------------------------------------------------------
    line("10. PREDICTIONS FOR NEW PATIENT RECORDS")
    val newPatients = Seq(
      ("P001", 6.0, 148.0, 72.0, 35.0, 0.0,   33.6, 0.627, 50.0),
      ("P002", 1.0,  85.0, 66.0, 29.0, 0.0,   26.6, 0.351, 31.0),
      ("P003", 8.0, 183.0, 64.0,  0.0, 0.0,   23.3, 0.672, 32.0),
      ("P004", 0.0, 137.0, 40.0, 35.0, 168.0, 43.1, 2.288, 33.0),
      ("P005", 2.0, 100.0, 70.0, 20.0, 80.0,  24.0, 0.200, 25.0),
      ("P006", 5.0, 166.0, 85.0, 40.0, 220.0, 38.5, 0.900, 55.0)
    ).toDF("PatientID" +: featureCols: _*)

    // same zero -> null treatment as training data, then the fitted pipeline does the rest
    val newPrepared = zeroMeansMissing.foldLeft(newPatients) { (df, c) =>
      df.withColumn(c, when(col(c) === 0, lit(null).cast("double")).otherwise(col(c)))
    }
    val probPositive = udf((v: org.apache.spark.ml.linalg.Vector) => v(1))
    best.fitted.transform(newPrepared)
      .select(col("PatientID"), col("Glucose"), col("BMI"), col("Age"),
        round(probPositive(col("probability")), 4).alias("P(Diabetes)"),
        col("prediction"),
        when(col("prediction") === 1.0, "LIKELY DIABETIC").otherwise("NOT DIABETIC").alias("Result"))
      .show(truncate = false)

    println("\nAll three models on the new patients:")
    results.foreach { r =>
      val preds = r.fitted.transform(newPrepared).select("PatientID", "prediction").as[(String, Double)].collect()
      println(f"  ${r.model}%-20s " + preds.map { case (id, p) => s"$id=${p.toInt}" }.mkString("  "))
    }

    println("\n>>> Spark UI: http://localhost:4040  (Jobs created by each fit(): iterative training stages)")
    println(">>> Take your screenshots, then press ENTER here to stop Spark...")
    StdIn.readLine()
    spark.stop()
  }
}
