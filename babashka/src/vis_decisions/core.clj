(ns vis-decisions.core
  (:require [babashka.fs :as fs]
            [cheshire.core :as json]
            [clojure.java.io :as io]
            [clojure.string :as str]
            [vis.extension :as vis])
  (:import [java.io OutputStream]
           [java.security DigestInputStream MessageDigest]))

(def ^:private required-files
  #{"model.safetensors" "encoder/config.json" "rl_agent_config.json"
    "tokenizer/tokenizer.json" "tokenizer/tokenizer_config.json"})

(defn- fail! [message]
  (throw (ex-info message {})))

(defn- checkpoint-root [path]
  (let [path (fs/expand-home path)]
    (if (fs/absolute? path)
      (fs/canonicalize path)
      (let [workspace (vis/workspace-root)]
        (when-not (and (string? workspace) (fs/absolute? workspace))
          (fail! "Vis did not return an absolute workspace path."))
        (fs/canonicalize (fs/path workspace path))))))

(defn- read-json [path]
  (json/parse-string-strict (slurp (fs/file path) :encoding "UTF-8")))

(defn- file-sha256 [path]
  (let [digest (MessageDigest/getInstance "SHA-256")]
    (with-open [in (DigestInputStream. (io/input-stream (fs/file path)) digest)]
      (.transferTo in (OutputStream/nullOutputStream)))
    (apply str (map #(format "%02x" %) (.digest digest)))))

(defn- inventory [root]
  (let [files (volatile! {})]
    (fs/walk-file-tree root
      {:visit-file (fn [path _]
                     (when (fs/sym-link? path)
                       (fail! "Training checkpoint contains a symlink."))
                     (when-not (fs/regular-file? path)
                       (fail! "Training checkpoint contains a special file."))
                     (let [name (str/join "/" (iterator-seq (.iterator (fs/relativize root path))))]
                       (when (str/includes? name "\\")
                         (fail! "Training checkpoint contains an unsafe path."))
                       (when-not (#{"PROVENANCE.json" "LICENSE.txt" ".vis-verified"} name)
                         (vswap! files assoc name path)))
                     :continue)
       :visit-file-failed (fn [_ error] (throw error))
       :post-visit-dir (fn [_ error] (when error (throw error)) :continue)})
    @files))

(defn- progress [metadata]
  (if (contains? metadata "partial")
    (let [{:strs [step max_steps fingerprint] :as row} (get metadata "partial")]
      (when-not (and (map? row) (= #{"step" "max_steps" "fingerprint"} (set (keys row)))
                     (integer? step) (integer? max_steps) (<= 1 step) (< step max_steps)
                     (string? fingerprint) (re-matches #"[a-f0-9]{64}" fingerprint))
        (fail! "Invalid partial training progress."))
      [step max_steps])
    [0 0]))

(defn inspect-checkpoint [path]
  (let [root (checkpoint-root path)
        provenance (fs/path root "PROVENANCE.json")]
    (when-not (and (fs/regular-file? provenance) (not (fs/sym-link? provenance)))
      (fail! "Training provenance is missing."))
    (let [{:strs [model revision kind format files] :as metadata} (read-json provenance)
          [step max-steps] (progress metadata)]
      (when-not (= "laya-typed-decisions" model)
        (fail! "Babashka inspects Laya checkpoints only. Use Decisions in Python for other models."))
      (when-not (and (= "training" kind) (= "safetensors" format) (string? revision)
                     (map? files) (every? #(contains? files %) required-files))
        (fail! "Only a complete Laya safetensors training checkpoint is supported."))
      (let [actual (inventory root)]
        (when-not (= (set (keys actual)) (set (keys files)))
          (fail! "Training checkpoint has untracked or missing files."))
        (doseq [[name target] actual]
          (let [{:strs [bytes sha256] :as item} (get files name)]
            (when-not (and (map? item) (integer? bytes) (= bytes (fs/size target))
                           (= sha256 (file-sha256 target)))
              (fail! (str "Training checkpoint checksum failed: " name))))))
      (let [encoder (read-json (fs/path root "encoder/config.json"))
            heads (get (read-json (fs/path root "rl_agent_config.json")) "head_layers")]
        (when-not (and (= "modernbert" (get encoder "model_type"))
                       (integer? heads) (pos? heads))
          (fail! "Only the complete Laya ModernBERT decision heads are supported.")))
      {"model_id" model "revision" revision "path" (str root) "step" step "max_steps" max-steps})))
