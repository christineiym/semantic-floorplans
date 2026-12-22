// Parse .bl files with the real buildLang scanner/parser and report errors.
// Usage (run by tools/validate_buildlang.sh): node validate_bl.js file1.bl [file2.bl ...]
import { ErrorReporter } from "./ErrorReporter";
import { InputStream } from "./InputStream";
import { Scanner } from "./SyntacticAnalyzer/Scanner";
import { Parser } from "./SyntacticAnalyzer/Parser";
import { SQLGenerator } from "./CodeGeneration/SQLGenerator";
import { readFileSync } from "fs";

let failed = 0;
for (const path of process.argv.slice(2)) {
    const errors = new ErrorReporter();
    let ok = true;
    let msg = "";
    try {
        const ast = new Parser(new Scanner(new InputStream(readFileSync(path, "utf-8")), errors), errors).parse();
        if (errors.hasErrors() || ast == null) {
            ok = false;
        } else {
            const gen = new SQLGenerator();
            gen.generateCode(ast);
        }
    } catch (e) {
        ok = false;
        msg = String(e);
    }
    if (!ok) {
        failed += 1;
        console.log(`FAIL ${path} ${msg}`);
        errors.outputErrors();
    } else {
        console.log(`OK   ${path}`);
    }
}
process.exit(failed > 0 ? 1 : 0);
