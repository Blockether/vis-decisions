(ns vis-decisions.extension
  (:require [vis-decisions.core :as tools]))

(defn- models
  []
  (tools/models))

(defn- fetch
  [model-ref destination]
  (tools/fetch model-ref destination))

(defn- inspect-checkpoint
  [path]
  (tools/inspect-checkpoint path))

(defn- train
  [checkpoint train-data eval-data training-config validation-policy output-dir]
  (tools/train checkpoint train-data eval-data training-config validation-policy output-dir))

(defn- prepare
  [checkpoint eval-data validation-policy output-dir]
  (tools/prepare checkpoint eval-data validation-policy output-dir))

(defn- package
  [inference-bundle destination]
  (tools/package inference-bundle destination))
