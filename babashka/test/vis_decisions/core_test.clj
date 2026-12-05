(ns vis-decisions.core-test
  (:require [babashka.fs :as fs]
            [cheshire.core :as json]
            [clojure.java.io :as io]
            [clojure.string :as str]
            [clojure.test :refer [deftest is run-tests testing]]
            [vis-decisions.core]
            [vis.extension :as vis]))

(def ^:private cases (json/parse-string (slurp (io/resource "decisions-tools.json"))))
(def ^:private tools (get-in (json/parse-string (slurp "../vis-extension.json")) ["groups" 0 "methods"]))

(load-file "extension.bb")

(defn- call-tool [{:strs [id parameters]} arguments]
  (let [tool (ns-resolve 'vis-decisions.extension (symbol (str "decisions--" (str/replace id "_" "-"))))]
    (apply tool (map #(get arguments (get % "name")) parameters))))

(defn- fixture! [root]
  (let [data "{}"
        names ["model.safetensors" "encoder/config.json" "rl_agent_config.json"
               "tokenizer/tokenizer.json" "tokenizer/tokenizer_config.json"]
        payloads (assoc (zipmap names (repeat data))
                   "encoder/config.json" "{\"model_type\":\"modernbert\"}"
                   "rl_agent_config.json" "{\"head_layers\":2}")]
    (doseq [[name text] payloads :let [file (fs/file root name)]]
      (io/make-parents file)
      (spit file text))
    (let [metadata {:model "laya-typed-decisions" :revision "pinned" :kind "training" :format "safetensors"
                    :files (into {} (map (fn [[name text]]
                                           [name {:bytes (count text)
                                                  :sha256 (case name
                                                            "encoder/config.json" "d469f437203b3bcb8595c62f5a0823ac628b25b3bbfc4a952cb6bc70dca8642b"
                                                            "rl_agent_config.json" "621ac78625464307eb6e7e72d03556591c525998492e5789f514b802a4bbf810"
                                                            "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a")}]) payloads))}]
      (spit (fs/file root "PROVENANCE.json") (json/generate-string metadata))
      metadata)))

(deftest inspects-a-checkpoint-in-the-workspace
  (fs/with-temp-dir [workspace {:prefix "decisions "}]
    (let [root (fs/canonicalize (fs/create-dir (fs/path workspace "checkpoint")))
          provenance (fs/file root "PROVENANCE.json")
          metadata (fixture! root)
          tool (first (filter #(= "inspect_checkpoint" (get % "id")) tools))
          invoke #(call-tool tool {"path" %})
          expected (assoc (get-in cases ["inspect_checkpoint" "result"]) "path" (str root))]
      (binding [vis/*host-call* (fn [op arg]
                                 (is (= [:workspace-root nil] [op arg]))
                                 (str workspace))]
        (is (= expected (invoke "checkpoint"))))
      (is (= expected (invoke (str root))))
      (binding [vis/*host-call* (constantly "relative")]
        (is (thrown-with-msg? clojure.lang.ExceptionInfo #"absolute workspace path" (invoke "checkpoint"))))
      (spit provenance (json/generate-string (assoc metadata :partial {:step 3 :max_steps 5 :fingerprint (apply str (repeat 64 "a"))})))
      (is (= (assoc expected "step" 3 "max_steps" 5) (invoke (str root))))
      (spit provenance (json/generate-string (assoc metadata :partial {:step 0})))
      (is (thrown-with-msg? clojure.lang.ExceptionInfo #"Invalid partial" (invoke (str root))))
      (spit provenance (json/generate-string (assoc metadata :model "other")))
      (is (thrown-with-msg? clojure.lang.ExceptionInfo #"Laya checkpoints only" (invoke (str root))))
      (spit provenance (json/generate-string metadata))
      (spit (fs/file root "extra") "extra")
      (is (thrown-with-msg? clojure.lang.ExceptionInfo #"untracked or missing" (invoke (str root))))
      (fs/delete (fs/path root "extra"))
      (fs/create-sym-link (fs/path root "extra") provenance)
      (is (thrown-with-msg? clojure.lang.ExceptionInfo #"symlink" (invoke (str root))))
      (fs/delete (fs/path root "extra"))
      (spit (fs/file root "model.safetensors") "[]")
      (is (thrown-with-msg? clojure.lang.ExceptionInfo #"checksum failed" (invoke (str root)))))))

(deftest unavailable-tools-explain-why
  (is (= (set (map #(get % "id") tools)) (set (keys cases))))
  (doseq [{:strs [id] :as tool} tools :when (not= id "inspect_checkpoint")]
    (testing id
      (is (thrown-with-msg? clojure.lang.ExceptionInfo
                            (if (#{"models" "fetch"} id) #"Network access" #"not available in Babashka")
                            (call-tool tool (get-in cases [id "arguments"])))))))

(defn -main [& _]
  (let [{:keys [fail error]} (run-tests 'vis-decisions.core-test)]
    (when (pos? (+ fail error)) (System/exit 1))))
