(ns vis-decisions.extension
  (:require [vis-decisions.core :as tools]))

(def vis-prompt
  "Use decisions.inspect_checkpoint to verify a local Laya training checkpoint. Use the standalone Decisions library to list model revisions, download checkpoints, train, export or package models.")

(defn- offline! []
  (throw (ex-info "Network access is not available in the Decisions worker. Use the standalone Decisions library to list or download models." {})))

(defn- backend! []
  (throw (ex-info "The Decisions model backend is not available in Babashka. Use the standalone Decisions library." {})))

(defn- decisions--models [] (offline!))

(defn- decisions--fetch [_model-ref _destination] (offline!))

(defn- decisions--inspect-checkpoint [path]
  (tools/inspect-checkpoint path))

(defn- decisions--train [_checkpoint _train-data _eval-data _training-config _validation-policy _output-dir]
  (backend!))

(defn- decisions--prepare [_checkpoint _eval-data _validation-policy _output-dir]
  (backend!))

(defn- decisions--package [_inference-bundle _destination]
  (backend!))
