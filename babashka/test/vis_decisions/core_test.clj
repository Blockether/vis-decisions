(ns vis-decisions.core-test
  (:require [babashka.fs :as fs]
            [babashka.process :as proc]
            [cheshire.core :as json]
            [clojure.java.io :as io]
            [clojure.string :as str]
            [clojure.test :refer [deftest is run-tests testing use-fixtures]]
            [vis-decisions.core]
            [vis.extension :as vis]))

(def ^:private cases (json/parse-string (slurp (io/resource "decisions-tools.json"))))
(def ^:private tools (get (json/parse-string (slurp "../vis-extension.json")) "tools"))

(def ^:private handlers
  (into {} (map (fn [{:keys [id fn]}] [(name id) fn]))
        (get-in (load-file "extension.bb") [:vis/extension :tools])))

(defn- call-tool [{:strs [id parameters]} arguments]
  (let [tool (get handlers id)]
    (apply tool (map #(get arguments (get % "name")) parameters))))

(use-fixtures :each
  (fn [f]
    (binding [vis/*host-call* (fn [op payload]
                                (is (= [:workspace-root nil] [op payload]))
                                "/decision workspace")]
      (f))))

(deftest every-tool-matches-the-python-fixture
  (is (= (set (map #(get % "id") tools)) (set (keys cases))))
  (doseq [{:strs [id] :as tool} tools
          :let [{:strs [arguments result error]} (get cases id)]]
    (testing id
      (with-redefs [fs/which (constantly "/test/bin/uv")
                    proc/process (fn [{:keys [cmd dir in shutdown]}]
                                   (is (= ["/test/bin/uv" "--no-config" "run" "--managed-python"
                                           "--python" "3.12" "--script"]
                                          (vec (butlast cmd))))
                                   (is (str/ends-with? (last cmd) "/vis_decisions/backend.py"))
                                   (is (= "/decision workspace" dir))
                                   (is (= proc/destroy-tree shutdown))
                                   (is (= {"tool" id "arguments" arguments} (json/parse-string in)))
                                   (delay {:exit 0 :out (json/generate-string {:result result})}))]
        (is (= result (call-tool tool arguments))))
      (with-redefs [fs/which (constantly "/test/bin/uv")
                    proc/process (constantly (delay {:exit 0 :out (json/generate-string {:error error})}))]
        (is (thrown-with-msg? clojure.lang.ExceptionInfo (re-pattern error)
                              (call-tool tool arguments)))))))

(deftest cannot-provision-a-backend
  (with-redefs [fs/which (constantly nil)]
    (is (thrown-with-msg? clojure.lang.ExceptionInfo #"Install uv" (vis-decisions.core/models))))
  (with-redefs [fs/which (constantly "/test/bin/uv")
                proc/process (constantly (delay {:exit 2}))]
    (is (thrown-with-msg? clojure.lang.ExceptionInfo #"Check that uv can install Python 3.12"
                          (vis-decisions.core/models)))))

(deftest requires-an-absolute-workspace-path
  (with-redefs [fs/which (constantly "/test/bin/uv")
                proc/process (fn [& _] (is false "Do not start a process without a workspace"))]
    (binding [vis/*host-call* (constantly "relative")]
      (is (thrown-with-msg? clojure.lang.ExceptionInfo #"absolute workspace path"
                            (vis-decisions.core/models))))))

(deftest rejects-invalid-backend-replies
  (with-redefs [fs/which (constantly "/test/bin/uv")]
    (doseq [[out error] [["not JSON" #"invalid JSON"]
                         ["{\"result\":null,\"error\":\"ambiguous\"}" #"invalid reply"]]]
      (with-redefs [proc/process (constantly (delay {:exit 0 :out out}))]
        (is (thrown-with-msg? clojure.lang.ExceptionInfo error (vis-decisions.core/models)))))))

(defn -main [& _]
  (let [{:keys [fail error]} (run-tests 'vis-decisions.core-test)]
    (when (pos? (+ fail error)) (System/exit 1))))
