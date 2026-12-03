(ns vis-decisions.core
  (:require [babashka.fs :as fs]
            [babashka.process :as proc]
            [cheshire.core :as json]
            [vis.extension]))

(def ^:private backend-script
  (str (fs/canonicalize (fs/path (fs/parent *file*) "backend.py"))))

(defn- workspace-root []
  (let [service (or (resolve 'vis.extension/workspace-root)
                    (throw (ex-info "Use a Vis build that supplies vis.extension/workspace-root." {})))
        root (service)]
    (when-not (and (string? root) (fs/absolute? root))
      (throw (ex-info "Vis did not return an absolute workspace path." {})))
    root))

(defn- backend-command []
  (let [uv (or (fs/which "uv")
               (throw (ex-info "Install uv on the Vis gateway PATH to run Decisions in Babashka." {})))]
    [(str uv) "--no-config" "run" "--managed-python" "--python" "3.12"
     "--script" backend-script]))

(defn- call-backend! [tool arguments]
  ;; The same host library handles paths and checkpoints in both runtimes.
  ;; Model-controlled values go only to its JSON input, never to a shell.
  (let [command (backend-command)
        opts {:dir (workspace-root)
              :env (dissoc (into {} (System/getenv))
                           "PYTHONPATH" "PYTHONHOME" "VIRTUAL_ENV" "CONDA_PREFIX")
              :in (json/generate-string {:tool tool :arguments arguments})
              :in-enc "UTF-8"
              :out :string
              :out-enc "UTF-8"
              :err :discard
              :shutdown proc/destroy-tree}
        {:keys [exit out]} (try @(proc/process (assoc opts :cmd command))
                                (catch java.io.IOException e
                                  (throw (ex-info "Cannot start the Decisions backend. Check the uv installation."
                                                  {} e))))]
    (when-not (zero? exit)
      (throw (ex-info (str "Cannot run the Decisions backend (exit " exit "). "
                           "Check that uv can install Python 3.12 and the pinned Decisions release.")
                      {})))
    (let [reply (try (json/parse-string-strict out)
                     (catch Exception e
                       (throw (ex-info "The Decisions backend returned invalid JSON." {} e))))]
      (cond
        (and (map? reply) (= #{"error"} (set (keys reply))) (string? (get reply "error")))
        (throw (ex-info (get reply "error") {}))

        (and (map? reply) (= #{"result"} (set (keys reply))))
        (get reply "result")

        :else
        (throw (ex-info "The Decisions backend returned an invalid reply." {}))))))

(defn models []
  (call-backend! "models" {}))

(defn fetch [model-ref destination]
  (call-backend! "fetch" {:model_ref model-ref :destination destination}))

(defn inspect-checkpoint [path]
  (call-backend! "inspect_checkpoint" {:path path}))

(defn train [checkpoint train-data eval-data training-config validation-policy output-dir]
  (call-backend! "train" {:checkpoint checkpoint
                         :train_data train-data
                         :eval_data eval-data
                         :training_config training-config
                         :validation_policy validation-policy
                         :output_dir output-dir}))

(defn prepare [checkpoint eval-data validation-policy output-dir]
  (call-backend! "prepare" {:checkpoint checkpoint
                           :eval_data eval-data
                           :validation_policy validation-policy
                           :output_dir output-dir}))

(defn package [inference-bundle destination]
  (call-backend! "package" {:inference_bundle inference-bundle :destination destination}))
