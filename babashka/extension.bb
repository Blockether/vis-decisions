(ns vis-decisions.extension
  (:require [vis-decisions.core :as tools]))

(def vis-prompt
  "Use (decisions/models) to list pinned model revisions. Use (decisions/fetch model-ref destination) to download a verified checkpoint. Use (decisions/train checkpoint train-data eval-data training-config validation-policy output-dir) to train or resume. Give separate training and evaluation rows. Use (decisions/prepare checkpoint eval-data validation-policy output-dir) to export without training. Use (decisions/package inference-bundle destination) to package only inference files. Training does not activate a gateway alias. To publish or activate a model, use the Decisions Python client.")

(defn- decisions--models
  []
  (tools/models))

(defn- decisions--fetch
  [model-ref destination]
  (tools/fetch model-ref destination))

(defn- decisions--inspect-checkpoint
  [path]
  (tools/inspect-checkpoint path))

(defn- decisions--train
  [checkpoint train-data eval-data training-config validation-policy output-dir]
  (tools/train checkpoint train-data eval-data training-config validation-policy output-dir))

(defn- decisions--prepare
  [checkpoint eval-data validation-policy output-dir]
  (tools/prepare checkpoint eval-data validation-policy output-dir))

(defn- decisions--package
  [inference-bundle destination]
  (tools/package inference-bundle destination))
