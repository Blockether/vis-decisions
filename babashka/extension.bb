;; Generate vis-extension.json with Vis implementation/print-manifest!.
(ns vis-decisions.extension
  (:require [vis-decisions.core :as tools]))

(defn- models
  "Read the public Vis release catalog without downloading model weights."
  []
  (tools/models))

(defn- fetch
  "Download and verify the pinned training checkpoint, not dependencies.

Use <id>@<revision> from models. Existing verified checkpoints are reused.
Large archives are joined from ordered parts and checked before extraction."
  [model-ref destination]
  (tools/fetch model-ref destination))

(defn- inspect-checkpoint
  "Verify every local checkpoint file and read its resumable step; no network."
  [path]
  (tools/inspect-checkpoint path))

(defn- train
  "Train or resume a checkpoint, then validate and export its heads.

Rows stay local. Matching partial runs resume; new rows start from saved weights.
Validation rows must be disjoint from training. No alias is activated."
  [checkpoint train-data eval-data training-config validation-policy output-dir]
  (tools/train checkpoint train-data eval-data training-config validation-policy output-dir))

(defn- prepare
  "Export and validate unchanged weights; never train or activate an alias."
  [checkpoint eval-data validation-policy output-dir]
  (tools/prepare checkpoint eval-data validation-policy output-dir))

(defn- package
  "Verify and package FP32 inference files for import; exclude checkpoint and rows."
  [inference-bundle destination]
  (tools/package inference-bundle destination))

{:vis/extension
 {:name "vis-decisions"
  :version "0.7.1"
  :description "Train, resume, validate and export Laya, GLiNER, Decision 2.0 and D3 models."
  :category :tools
  :alias :decisions
  :prompts {:python "decisions trains Laya, GLiNER, Decision 2.0 and D3 with one runtime. fetch downloads only a verified checkpoint. train accepts local labeled rows and disjoint held-out rows, and resumes matching partial checkpoints. prepare exports without training; package includes inference files only. Training does not activate a gateway alias. Publishing and activation use the Decisions Python client."
            :babashka "Use (decisions/models) to list pinned model revisions. Use (decisions/fetch model-ref destination) to download a verified checkpoint. Use (decisions/train checkpoint train-data eval-data training-config validation-policy output-dir) to train or resume. Give separate training and evaluation rows. Use (decisions/prepare checkpoint eval-data validation-policy output-dir) to export without training. Use (decisions/package inference-bundle destination) to package only inference files. Training does not activate a gateway alias. To publish or activate a model, use the Decisions Python client."}
  :implementations {:python {:entry "extension.py"}}
  :tools [{:id :models
           :fn #'models
           :tag :observation
           :activity {:presenter :generic :label "Read decision model catalog" :show-start false}
           :parameters []
           :result {:type "array"
                    :items {:type "object"
                            :properties {:model_id {:type "string"}
                                         :revision {:type "string"}
                                         :inference_bytes {:type "integer" :minimum 0}
                                         :training_bytes {:type "integer" :minimum 0}}
                            :required ["model_id" "revision" "inference_bytes" "training_bytes"]
                            :additionalProperties false}}}
          {:id :fetch
           :fn #'fetch
           :tag :mutation
           :activity {:presenter :generic :label "Download training checkpoint"}
           :parameters [{:name :model_ref :type :string :required true}
                        {:name :destination :type :string :required true}]
           :result {:type "object"
                    :properties {:model_id {:type "string"}
                                 :revision {:type "string"}
                                 :path {:type "string"}
                                 :step {:type "integer" :minimum 0}
                                 :max_steps {:type "integer" :minimum 0}}
                    :required ["model_id" "revision" "path" "step" "max_steps"]
                    :additionalProperties false}}
          {:id :inspect_checkpoint
           :fn #'inspect-checkpoint
           :tag :observation
           :activity {:presenter :generic :label "Verify training checkpoint" :show-start false}
           :parameters [{:name :path :type :string :required true}]
           :result {:type "object"
                    :properties {:model_id {:type "string"}
                                 :revision {:type "string"}
                                 :path {:type "string"}
                                 :step {:type "integer" :minimum 0}
                                 :max_steps {:type "integer" :minimum 0}}
                    :required ["model_id" "revision" "path" "step" "max_steps"]
                    :additionalProperties false}}
          {:id :train
           :fn #'train
           :tag :mutation
           :activity {:presenter :generic :label "Train decision model"}
           :parameters [{:name :checkpoint :type :string :required true}
                        {:name :train_data :type :string :required true}
                        {:name :eval_data :type :string :required true}
                        {:name :training_config :type :string :required true}
                        {:name :validation_policy :type :string :required true}
                        {:name :output_dir :type :string :required true}]
           :result {:type "object"
                    :properties {:checkpoint_dir {:type "string"}
                                 :inference_bundle {:type "string"}
                                 :validation_report {:type "string"}
                                 :decision_accuracy {:type "number" :minimum 0 :maximum 1}
                                 :action_accuracy {:anyOf [{:type "number" :minimum 0 :maximum 1}
                                                           {:type "null"}]}}
                    :required ["checkpoint_dir"
                               "inference_bundle"
                               "validation_report"
                               "decision_accuracy"
                               "action_accuracy"]
                    :additionalProperties false}}
          {:id :prepare
           :fn #'prepare
           :tag :mutation
           :activity {:presenter :generic :label "Export decision model"}
           :parameters [{:name :checkpoint :type :string :required true}
                        {:name :eval_data :type :string :required true}
                        {:name :validation_policy :type :string :required true}
                        {:name :output_dir :type :string :required true}]
           :result {:type "object"
                    :properties {:checkpoint_dir {:type "string"}
                                 :inference_bundle {:type "string"}
                                 :validation_report {:type "string"}
                                 :decision_accuracy {:type "number" :minimum 0 :maximum 1}
                                 :action_accuracy {:anyOf [{:type "number" :minimum 0 :maximum 1}
                                                           {:type "null"}]}}
                    :required ["checkpoint_dir"
                               "inference_bundle"
                               "validation_report"
                               "decision_accuracy"
                               "action_accuracy"]
                    :additionalProperties false}}
          {:id :package
           :fn #'package
           :tag :mutation
           :activity {:presenter :generic :label "Package decision model"}
           :parameters [{:name :inference_bundle :type :string :required true}
                        {:name :destination :type :string :required true}]
           :result {:type "object"
                    :properties {:path {:type "string"}
                                 :sha256 {:type "string" :pattern "^[0-9a-f]{64}$"}
                                 :bytes {:type "integer" :minimum 0}}
                    :required ["path" "sha256" "bytes"]
                    :additionalProperties false}}]}}
